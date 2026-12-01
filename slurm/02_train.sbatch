#!/bin/bash
#SBATCH --job-name=opsd-train
#SBATCH --account=def-CHANGEME
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --array=0-14
#SBATCH --output=logs/%x-%A_%a.out

# Step 3: one array task per (cell, seed). 5 cells x 3 seeds = 15 tasks.
# Index i -> cell CELLS[i % 5], seed i / 5. Off-policy cells (A, B, E) finish much
# faster than on-policy ones (C, D), which generate rollouts every step.
#
# Run a subset, e.g. only seed 0:   sbatch --array=0-4 slurm/02_train.sbatch
# Only cells C and D for 3 seeds:   sbatch --array=2,3,7,8,12,13 slurm/02_train.sbatch
source slurm/env.sh   # before 'set -u': module/venv scripts may use unset variables
set -euo pipefail
CONFIG=${CONFIG:-configs/qwen3_4b.yaml}

CELLS=(A B C D E)
IDX=${SLURM_ARRAY_TASK_ID:-0}
CELL=${CELLS[$((IDX % 5))]}
SEED=$((IDX / 5))

python scripts/train.py --config "$CONFIG" --cell "$CELL" --seed "$SEED" ${EXTRA_OVERRIDES:+--override $EXTRA_OVERRIDES}
