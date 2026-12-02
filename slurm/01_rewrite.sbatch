#!/bin/bash
#SBATCH --job-name=opsd-rewrite
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=14
#SBATCH --mem=128G
#SBATCH --time=03:00:00
# Steps 1-2: select problems, then generate self-rewritten traces with vLLM.
set -Eeuo pipefail
STAGE=rewrite
source slurm/common.sh
setup_env
preflight_gpu

python scripts/prepare_data.py --config "$CONFIG" --override "${OVERRIDE_ARGS[@]}"
python scripts/rewrite_traces.py --config "$CONFIG" --override "${OVERRIDE_ARGS[@]}"
n=$(wc -l < "$RUN_DIR/data/train.jsonl")
(( n > 0 )) || { echo "no training rows after the rewrite filter" >&2; exit 1; }
set_status SUCCEEDED "train_rows=$n"
