#!/bin/bash
#SBATCH --job-name=opsd-eval
#SBATCH --account=def-CHANGEME
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out

# Steps 4-5: evaluate the base model and every final adapter, then summarize.
source slurm/env.sh   # before 'set -u': module/venv scripts may use unset variables
set -euo pipefail
CONFIG=${CONFIG:-configs/qwen3_4b.yaml}
RUN_NAME=$(python -c "import sys; sys.path.insert(0,'src'); from opsd_ablation.config import load_config; print(load_config('$CONFIG')['run_name'])")
RUNS_DIR=runs/$RUN_NAME
CKPT=${CKPT:-final}

python scripts/evaluate.py --config "$CONFIG" --runs_dir "$RUNS_DIR" --checkpoint_name "$CKPT" --include_base
python scripts/summarize.py "$RUNS_DIR/eval_$CKPT.jsonl" | tee "$RUNS_DIR/summary_$CKPT.md"
