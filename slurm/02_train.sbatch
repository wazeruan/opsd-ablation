#!/bin/bash
#SBATCH --job-name=opsd-train
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=14
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --signal=B:USR1@600
# Step 3: one array task per (cell, seed). Index i -> cell CELLS[i % 5], seed i / 5.
# Set RESUME=1 to continue each task from <run>/<cell>_seed<k>/state.
set -Eeuo pipefail
STAGE=train
source slurm/common.sh
setup_env

CELLS=(A B C D E)
IDX=${SLURM_ARRAY_TASK_ID:?submit as an array}
CELL=${CELLS[$((IDX % 5))]}
SEED=$((IDX / 5))
OUT="$RUN_DIR/${CELL}_seed${SEED}"

[[ -s "$RUN_DIR/data/train.jsonl" ]] || { echo "missing $RUN_DIR/data/train.jsonl (rewrite stage)" >&2; exit 2; }
RESUME_FLAG=()
if [[ "${RESUME:-0}" == 1 ]]; then
    [[ -f "$OUT/state/trainer_state.pt" ]] || { echo "RESUME=1 but no state in $OUT" >&2; exit 2; }
    RESUME_FLAG=(--resume)
fi
preflight_gpu

# Near the time limit Slurm sends USR1 to this shell; forward it so the trainer saves state.
python scripts/train.py --config "$CONFIG" --cell "$CELL" --seed "$SEED" --output_dir "$OUT" \
    "${RESUME_FLAG[@]}" --override "${OVERRIDE_ARGS[@]}" &
PY_PID=$!
trap 'echo "USR1: asking trainer to checkpoint"; kill -USR1 "$PY_PID" 2>/dev/null || true' USR1
trap 'echo "TERM: asking trainer to checkpoint"; kill -TERM "$PY_PID" 2>/dev/null || true' TERM
set +e
wait "$PY_PID"; rc=$?
while (( rc > 128 )) && kill -0 "$PY_PID" 2>/dev/null; do wait "$PY_PID"; rc=$?; done  # wait returns early on a trapped signal
set -e
trap - ERR
case $rc in
    0)  [[ -f "$OUT/final/adapter_config.json" ]] || { set_status FAILED "exit=0 but no final adapter"; exit 1; }
        set_status SUCCEEDED "cell=$CELL seed=$SEED" ;;
    75) set_status PREEMPTED "cell=$CELL seed=$SEED state=$OUT/state (resubmit this task with --resume)"; exit 75 ;;
    *)  set_status FAILED "cell=$CELL seed=$SEED exit=$rc"; exit "$rc" ;;
esac
