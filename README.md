# OPSD ablation: is it the policy, the signal, or the style?

On-policy self-distillation ([OPSD, Zhao et al. 2026](https://arxiv.org/abs/2601.18734)) beats SFT on the
same verified math solutions. But OPSD changes three things at once compared with SFT:

1. **Policy** – it trains on the student's own rollouts instead of fixed text.
2. **Signal** – it matches the teacher's full next-token distribution instead of a one-hot label.
3. **Style** – its supervision comes from the model itself, not from text written by someone else.

This repo separates them with a 2×2 design plus a reference cell. The teacher is always the same
model, prompted with the verified reference solution; only the student's view lacks it.

| | **Hard signal** (one target token, cross-entropy) | **Soft signal** (full-vocab divergence to teacher) |
|---|---|---|
| **Off-policy** (fixed self-rewritten traces) | **A** – SFT on self-rewritten traces | **B** – teacher-forced KD on the same traces |
| **On-policy** (student's own rollouts) | **C** – CE to the teacher's top-1 token | **D** – OPSD |
| *Reference* | **E** – SFT on the original reference solutions (OPSD's own SFT baseline) | |

| Comparison | Isolates |
|---|---|
| E vs A | style: someone else's text vs the model's own rewrite |
| A vs C, B vs D | on-policy vs off-policy, signal held fixed |
| A vs B, C vs D | soft vs hard signal, policy held fixed |
| (D − C) − (B − A) | interaction: does the soft signal matter more on-policy? |

> Note on E: the OPSD paper describes its SFT baseline as expert trajectories, but its released
> `sft_train.py` trains on the dataset's `solution` field — the same text the teacher sees as
> privileged context. Cell E reproduces that code path.

## What is held equal across cells

* the same problems, in the same seeded order, for the same number of optimizer steps;
* problems without a valid self-rewrite are dropped for **all** cells;
* the same token budget for traces and rollouts (`max_response_tokens`, default 1024);
* the same chat template, LoRA config, learning rate, clipping and token-mean loss normalization;
* B and D share the same divergence, temperature and clipping; C and D share rollout sampling.

Defaults follow the OPSD repo's non-thinking Qwen3-4B script: LoRA r64/α128 on all projections,
lr 5e-6, grad-norm clip 0.1, frozen teacher (`--fixed_teacher`), forward KL (β = 0), 1024-token
rollouts at T = 1.1 / top-p 0.95 / top-k 20, 32 problems per step.

## Pipeline

```
download_assets.py ─► prepare_data.py ─► rewrite_traces.py ─► train.py (×5 cells ×3 seeds) ─► evaluate.py ─► summarize.py
   (login node)        select problems    self-rewrites, vLLM     1 GPU each                 vLLM + LoRA     2×2 effects
```

| Script | Does |
|---|---|
| `scripts/download_assets.py` | model + `siyanzhao/Openthoughts_math_30k_opsd` + MATH-500 / AIME24 / AIME25 into `assets/` |
| `scripts/prepare_data.py` | keeps problems whose reference fits the budget and boxes the gold answer |
| `scripts/rewrite_traces.py` | model + reference → own solution; keeps correct, untruncated rewrites that never mention the reference |
| `scripts/train.py` | trains one cell (`--cell A..E --seed N`) |
| `scripts/evaluate.py` | avg@k and pass@k for the base model and every adapter |
| `scripts/summarize.py` | mean ± std over seeds, plus on-policy / soft-signal / interaction / style effects |

## Setup

```bash
git clone https://github.com/wazeruan/opsd-ablation.git && cd opsd-ablation
python -m venv ~/venvs/opsd && source ~/venvs/opsd/bin/activate
pip install -r requirements.txt
python scripts/download_assets.py --model Qwen/Qwen3-4B --model Qwen/Qwen3-1.7B   # needs internet
python -m pytest -q tests/test_losses.py && python tests/smoke_test.py            # CPU, ~1 min
```

On Alliance (Compute Canada) clusters, download on a login node (jobs run with the Hugging Face
offline flags) and let each job build its venv in `$SLURM_TMPDIR` from the Alliance wheelhouse
(`module load StdEnv/2023 python/3.12 arrow gcc opencv/4.14.0`; every requirement, including vLLM, has a wheel there, and vLLM's OpenCV dependency comes from the module):

```bash
module load StdEnv/2023 python/3.12
virtualenv --no-download .venv-login && .venv-login/bin/pip install --no-index huggingface_hub
HF_HOME=$PWD/.cache/huggingface HF_HUB_DISABLE_XET=1 .venv-login/bin/python scripts/download_assets.py --model Qwen/Qwen3-4B
```

## Run on a SLURM cluster

`slurm/submit.sh` is the only entry point. It requires `--account`, claims a fresh run directory
(`runs/<run_name>`, then `-001`, ...), writes timestamped logs to `logs/`, a `receipt.tsv` and atomic
status files (`SUBMITTED`, `STARTED`, `SUCCEEDED` / `FAILED` / `PREEMPTED`) under the run directory.

```bash
slurm/submit.sh submit --account def-x --pipeline smoke     # ~1 h pilot of every stage on an H100 MIG slice
slurm/submit.sh submit --account def-x                      # rewrite -> 15 training tasks -> eval (afterok)
slurm/submit.sh status  --run-dir runs/qwen3_4b             # squeue/sacct per job + status files
slurm/submit.sh logs    --run-dir runs/qwen3_4b
slurm/submit.sh results --run-dir runs/qwen3_4b
slurm/submit.sh --help
```

Each job checks the GPU, CUDA and BF16 before writing `STARTED`. Training tasks get `SIGUSR1` 10 minutes
before their 24 h limit, save `<run>/<cell>_seed<k>/state/` and exit 75 (`PREEMPTED`); continue them with

```bash
slurm/submit.sh submit --account def-x --pipeline train --run-dir runs/qwen3_4b --resume --array 2,3
```

A non-finite loss or gradient stops a run with exit 3; start a new run directory rather than resuming it.
Subsets and variants: `--array 0-4` (seed 0 only), `--array 2,3,7,8,12,13` (C and D),
`--override train.divergence=jsd`, `--config configs/qwen3_1.7b.yaml`.

## Run on one multi-GPU server (no SLURM)

```bash
python scripts/launch_local.py --config configs/qwen3_4b.yaml --gpus 0,1,2,3
```

Runs the rewrite step, queues the 15 training runs across the GPUs (on-policy cells first), then
evaluates and summarizes. Logs go to `logs/`.

## Outputs

```
runs/<run_name>/<cell>_seed<seed>/config.json      full resolved config
                                 /metrics.jsonl    per step: loss, tokens, grad norm, resp_len,
                                                   rollout_acc / rollout_truncated (C, D)
                                 /checkpoint-*/    LoRA adapters every save_every steps
                                 /final/
runs/<run_name>/eval_final.jsonl                   one line per evaluated model
runs/<run_name>/summary_final.md                   table + factorial effects
```

## Config knobs worth knowing

| Key | Default | Notes |
|---|---|---|
| `train.teacher_mode` | `frozen` | `frozen` = initial model (adapter disabled); `live` = current weights |
| `train.divergence` | `forward_kl` | `forward_kl`, `reverse_kl`, `jsd` (+ `jsd_beta`) |
| `train.elem_clip` | `null` | OPSD's per-vocab-entry clip; `configs/opsd_faithful.yaml` sets 1e-6 |
| `train.max_response_tokens` | 1024 | trace truncation and rollout length; the OPSD paper found 2048+ better |
| `data.num_problems` | 8000 | problems before the rewrite filter |
| `rewrite.n_samples` | 4 | rewrites per problem; one valid rewrite is kept |

Any key can be overridden from the command line: `--override train.lr=1e-5 train.max_steps=400`.

## Known limitations

* On-policy rollouts use Hugging Face `generate`, which is much slower than vLLM. C and D therefore take
  several times longer than A, B and E. Swapping in a colocated vLLM engine is the obvious speed-up.
* Single-GPU training per run (batch of 32 problems via gradient accumulation, one sequence at a time).
  Fine for 1.7B–8B with LoRA on an 80 GB card; larger models need FSDP/DeepSpeed.
* AIME has 30 problems per year; use the 3 seeds and MATH-500 before reading much into small gaps.
* No forgetting benchmark is included; `lm-eval-harness` with `--model_args pretrained=...,peft=<adapter>`
  on e.g. MMLU or IFEval is the easiest add-on.
