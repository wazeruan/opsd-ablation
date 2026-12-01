#!/bin/bash
# Submit the whole pipeline with dependencies:
#   rewrite (1 GPU) -> 15 training tasks (1 GPU each) -> evaluation (1 GPU)
#
#   CONFIG=configs/qwen3_4b.yaml bash slurm/submit_all.sh
#   ACCOUNT=def-yoursupervisor CONFIG=configs/qwen3_1.7b.yaml bash slurm/submit_all.sh
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
export CONFIG=${CONFIG:-configs/qwen3_4b.yaml}
ACC=${ACCOUNT:+--account=$ACCOUNT}

j1=$(sbatch --parsable $ACC --export=ALL slurm/01_prepare_and_rewrite.sbatch)
j2=$(sbatch --parsable $ACC --export=ALL --dependency=afterok:$j1 slurm/02_train.sbatch)
j3=$(sbatch --parsable $ACC --export=ALL --dependency=afterok:$j2 slurm/03_eval.sbatch)
echo "submitted: rewrite=$j1  train=$j2 (array)  eval=$j3   config=$CONFIG"
