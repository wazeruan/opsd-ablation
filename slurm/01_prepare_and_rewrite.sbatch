#!/bin/bash
#SBATCH --job-name=opsd-rewrite
#SBATCH --account=def-CHANGEME
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out

# Steps 1-2: select problems, then generate self-rewritten traces with vLLM.
source slurm/env.sh   # before 'set -u': module/venv scripts may use unset variables
set -euo pipefail
CONFIG=${CONFIG:-configs/qwen3_4b.yaml}

python scripts/prepare_data.py --config "$CONFIG"
python scripts/rewrite_traces.py --config "$CONFIG"
