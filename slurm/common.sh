# Sourced by every job script (not executed). Provides environment setup, a GPU
# preflight, atomic status files and a venv built in $SLURM_TMPDIR.
#
# Jobs are submitted by slurm/submit.sh with --chdir=<repo root>, so every path here is
# relative to the repo root. Required env (set by submit.sh): RUN_DIR, CONFIG.
# Optional: OVERRIDES (space-separated key=value config overrides), MODULES, PYVER.

# vLLM needs OpenCV, which the Alliance wheelhouse provides only through this module.
MODULES_DEFAULT="StdEnv/2023 python/${PYVER:-3.12} arrow gcc opencv/4.14.0"

load_modules() {
    # Module scripts may reference unset variables, so relax -u while loading.
    set +u
    # shellcheck disable=SC2086
    module load ${MODULES:-$MODULES_DEFAULT}
    set -u
    module -t list 2>&1 | tr '\n' ' ' > "$STATUS_DIR/$TASK_TAG.modules"
}

# Atomic status file: <run>/status/<tag>.<STATE>, content written via temp + rename.
set_status() {
    local state=$1; shift
    local f="$STATUS_DIR/$TASK_TAG.$state"
    printf '%s\n' "time=$(date -u +%Y-%m-%dT%H:%M:%SZ) job=${SLURM_JOB_ID:-none} array_task=${SLURM_ARRAY_TASK_ID:-none} host=$(hostname) $*" > "$f.tmp"
    mv -f "$f.tmp" "$f"
}

setup_env() {
    : "${RUN_DIR:?RUN_DIR must be set}" "${CONFIG:?CONFIG must be set}"
    [[ -n "$RUN_DIR" && -d "$RUN_DIR" ]] || { echo "RUN_DIR '$RUN_DIR' is not a directory" >&2; exit 2; }
    [[ -f "$CONFIG" ]] || { echo "CONFIG '$CONFIG' not found" >&2; exit 2; }
    STATUS_DIR="$RUN_DIR/status"
    mkdir -p "$STATUS_DIR"
    TASK_TAG="${STAGE:?STAGE must be set}${SLURM_ARRAY_TASK_ID:+_${SLURM_ARRAY_TASK_ID}}"

    export HF_HOME="$PWD/.cache/huggingface"
    export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
    export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
    # vLLM's engine core is a subprocess; fork fails once CUDA is initialized in the parent.
    export VLLM_WORKER_MULTIPROC_METHOD=spawn
    # FlashInfer's sampler JIT-compiles with nvcc, which compute nodes lack; use vLLM's PyTorch sampler.
    export VLLM_USE_FLASHINFER_SAMPLER=0
    read -r -a OVERRIDE_ARGS <<< "${OVERRIDES:-}"

    trap 'rc=$?; set_status FAILED "exit=$rc line=$LINENO"; exit $rc' ERR
    trap 'set_status FAILED "signal=TERM"; exit 143' TERM
    trap 'set_status FAILED "signal=INT"; exit 130' INT

    load_modules
    local venv="${SLURM_TMPDIR:?SLURM_TMPDIR unset: run this through sbatch}/env"
    virtualenv --no-download -q "$venv"
    # shellcheck disable=SC1091
    source "$venv/bin/activate"
    pip install --no-index -q --upgrade pip
    pip install --no-index -q -r requirements.txt
    pip freeze --local > "$STATUS_DIR/$TASK_TAG.pip-freeze.txt"
}

# Writes STARTED only after the GPU, CUDA and BF16 are confirmed on this node.
preflight_gpu() {
    local want=${EXPECT_GPU:-H100}
    local gpus
    gpus=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)
    grep -q "$want" <<< "$gpus" || { echo "expected a $want GPU, got: $gpus" >&2; return 1; }
    python - <<'PY'
import torch
assert torch.cuda.is_available(), "CUDA not available"
assert torch.cuda.is_bf16_supported(), "BF16 not supported"
x = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16)
assert torch.isfinite(x @ x).all()
print(f"preflight ok: torch {torch.__version__} cuda {torch.version.cuda} device {torch.cuda.get_device_name(0)}")
PY
    set_status STARTED "gpus=[$gpus]"
}
