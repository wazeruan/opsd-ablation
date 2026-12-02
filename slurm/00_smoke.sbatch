#!/bin/bash
#SBATCH --job-name=opsd-smoke
#SBATCH --gpus=h100_3g.40gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=100G
#SBATCH --time=02:00:00
# Real-GPU pilot: unit tests, the tiny-model smoke test, then every pipeline stage on a
# handful of problems with the real model (prepare -> rewrite -> 2 steps per cell -> eval).
set -Eeuo pipefail
STAGE=smoke
source slurm/common.sh
setup_env
EXPECT_GPU=${EXPECT_GPU:-H100} preflight_gpu

MODEL_PATH=$(python -c "import sys; sys.path.insert(0,'src'); from opsd_ablation.config import load_config; print(load_config('$CONFIG')['model']['path'])")
[[ -f "$MODEL_PATH/config.json" ]] || { echo "model missing at $MODEL_PATH; run download_assets.py" >&2; exit 2; }

python -m pytest -q tests/test_losses.py
python tests/smoke_test.py --tokenizer "$MODEL_PATH"

D="$RUN_DIR/data"
PILOT=("${OVERRIDE_ARGS[@]}" "data.num_problems=16" "rewrite.n_samples=2" "rewrite.gpu_memory_utilization=0.8"
       "train.max_steps=2" "train.problems_per_step=4" "train.rollout_batch_size=4" "train.save_every=1"
       "eval.n_samples={math500: 1, aime24: 1, aime25: 1}" "eval.max_tokens=1024" "eval.gpu_memory_utilization=0.8")
python scripts/prepare_data.py --config "$CONFIG" --override "${PILOT[@]}"
python scripts/rewrite_traces.py --config "$CONFIG" --override "${PILOT[@]}"
[[ -s "$D/train.jsonl" ]] || { echo "rewrite produced no training rows" >&2; exit 1; }
for CELL in A B C D E; do
    python scripts/train.py --config "$CONFIG" --cell "$CELL" --seed 0 --output_dir "$RUN_DIR/${CELL}_seed0" \
        --override "${PILOT[@]}"
done
python scripts/evaluate.py --config "$CONFIG" --runs_dir "$RUN_DIR" --checkpoint_name final --include_base \
    --limit 8 --override "${PILOT[@]}"
python scripts/summarize.py "$RUN_DIR/eval_final.jsonl" | tee "$RUN_DIR/summary_final.md"
nvidia-smi --query-gpu=memory.used,memory.total --format=csv
set_status SUCCEEDED
