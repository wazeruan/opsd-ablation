#!/bin/bash
#SBATCH --job-name=opsd-eval
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=14
#SBATCH --mem=128G
#SBATCH --time=12:00:00
# Steps 4-5: evaluate the base model and every final adapter, then summarize.
# EXPECT_RUNS (default 15) is how many <cell>_seed<k>/final adapters must exist.
set -Eeuo pipefail
STAGE=eval
source slurm/common.sh
setup_env

CKPT=${CKPT:-final}
n=$(find "$RUN_DIR" -mindepth 3 -maxdepth 3 -path "*_seed*/$CKPT/adapter_config.json" | wc -l)
(( n == ${EXPECT_RUNS:-15} )) || { echo "found $n $CKPT adapters, expected ${EXPECT_RUNS:-15}" >&2; exit 2; }
[[ ! -e "$RUN_DIR/eval_$CKPT.jsonl" ]] || { echo "$RUN_DIR/eval_$CKPT.jsonl exists; not appending" >&2; exit 2; }
preflight_gpu

python scripts/evaluate.py --config "$CONFIG" --runs_dir "$RUN_DIR" --checkpoint_name "$CKPT" --include_base \
    --override "${OVERRIDE_ARGS[@]}"
python - "$RUN_DIR/eval_$CKPT.jsonl" <<'PY'
import json, math, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
vals = [v for r in rows for b in r.values() if isinstance(b, dict) for v in b.values()]
assert vals and all(math.isfinite(v) for v in vals), "non-finite eval metric"
print(f"{len(rows)} targets evaluated, all metrics finite")
PY
python scripts/summarize.py "$RUN_DIR/eval_$CKPT.jsonl" | tee "$RUN_DIR/summary_$CKPT.md"
set_status SUCCEEDED "targets=$((n + 1))"
