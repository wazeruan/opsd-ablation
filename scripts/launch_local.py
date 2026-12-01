"""Run the pipeline on a single multi-GPU server without SLURM.

Training runs are queued across the listed GPUs, one run per GPU at a time.

    python scripts/launch_local.py --config configs/qwen3_4b.yaml --gpus 0,1,2,3
    python scripts/launch_local.py --config configs/qwen3_4b.yaml --gpus 0,1 --cells C D --seeds 0 \
        --skip_rewrite --skip_eval
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(cmd: list[str], gpu: str) -> None:
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu}
    print("+", " ".join(cmd), f"[GPU {gpu}]", flush=True)
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--cells", nargs="*", default=list("ABCDE"))
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--skip_rewrite", action="store_true")
    ap.add_argument("--skip_eval", action="store_true")
    args = ap.parse_args()
    gpus = args.gpus.split(",")
    py = sys.executable
    (ROOT / "logs").mkdir(exist_ok=True)

    if not args.skip_rewrite:
        run([py, "scripts/prepare_data.py", "--config", args.config], gpus[0])
        run([py, "scripts/rewrite_traces.py", "--config", args.config], gpus[0])

    # On-policy cells are slowest; start them first so the queue finishes sooner.
    jobs = [(c, s) for s in args.seeds for c in sorted(args.cells, key=lambda c: c not in "CD")]
    running: dict[str, tuple[subprocess.Popen, str]] = {}
    failed = []
    while jobs or running:
        for gpu in gpus:
            if gpu not in running and jobs:
                cell, seed = jobs.pop(0)
                log = open(ROOT / "logs" / f"train_{Path(args.config).stem}_{cell}_seed{seed}.log", "w")
                cmd = [py, "scripts/train.py", "--config", args.config, "--cell", cell, "--seed", str(seed)]
                print("+", " ".join(cmd), f"[GPU {gpu}]", flush=True)
                proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                        env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu})
                running[gpu] = (proc, f"{cell}_seed{seed}")
        for gpu, (proc, name) in list(running.items()):
            if proc.poll() is not None:
                print(f"done {name} (exit {proc.returncode})", flush=True)
                if proc.returncode != 0:
                    failed.append(name)
                del running[gpu]
        time.sleep(10)
    if failed:
        raise SystemExit(f"failed runs: {failed} (see logs/)")

    if not args.skip_eval:
        sys.path.insert(0, str(ROOT / "src"))
        from opsd_ablation.config import load_config

        runs_dir = f"runs/{load_config(ROOT / args.config)['run_name']}"
        run([py, "scripts/evaluate.py", "--config", args.config, "--runs_dir", runs_dir, "--include_base"], gpus[0])
        run([py, "scripts/summarize.py", f"{runs_dir}/eval_final.jsonl"], gpus[0])


if __name__ == "__main__":
    main()
