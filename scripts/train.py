"""Step 3: train one cell.

    python scripts/train.py --config configs/qwen3_4b.yaml --cell D --seed 0
    python scripts/train.py --config configs/qwen3_4b.yaml --cell B --seed 1 \
        --override train.divergence=jsd train.jsd_beta=0.5

Output: runs/<run_name>/<cell>_seed<seed>/{config.json, metrics.jsonl, checkpoint-*/, final/}
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from opsd_ablation.config import load_config  # noqa: E402
from opsd_ablation.trainer import NonFiniteError, Preempted, train  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--cell", required=True, choices=list("ABCDE"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--override", nargs="*", default=[])
    ap.add_argument("--output_dir", default=None)
    ap.add_argument("--resume", action="store_true",
                    help="continue from <output_dir>/state; the config must match the saved config.json")
    args = ap.parse_args()
    cfg = load_config(args.config, args.override)

    out = args.output_dir or str(
        Path(cfg["train"].get("output_root", "runs")) / cfg.get("run_name", "run") / f"{args.cell}_seed{args.seed}"
    )
    print(f"cell {args.cell} seed {args.seed} -> {out}{' (resume)' if args.resume else ''}", flush=True)
    try:
        train(cfg, args.cell, args.seed, out, resume=args.resume)
    except Preempted as e:
        print(f"PREEMPTED: {e}", flush=True)
        raise SystemExit(75)  # EX_TEMPFAIL: resumable
    except NonFiniteError as e:
        print(f"NONFINITE: {e}", flush=True)
        raise SystemExit(3)


if __name__ == "__main__":
    main()
