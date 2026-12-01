# Sourced by every job. Edit for your cluster.
#
# Alliance (Compute Canada) example, e.g. on Narval / Fir / Rorqual:
#   module load StdEnv/2023 python/3.11 cuda/12.2 arrow
#   source $HOME/venvs/opsd/bin/activate
# Compute nodes there have no internet, so run scripts/download_assets.py on a login
# node first; the offline flags below then stop any network calls.

module load StdEnv/2023 python/3.11 cuda/12.2 arrow 2>/dev/null || true
source "${VENV:-$HOME/venvs/opsd}/bin/activate"

export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

# Repo root (the directory you submit from).
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
mkdir -p logs
