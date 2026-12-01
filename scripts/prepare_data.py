"""Step 1: select training problems (length-filtered, with a checkable answer).

    python scripts/prepare_data.py --config configs/qwen3_4b.yaml
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from opsd_ablation.config import load_config  # noqa: E402
from opsd_ablation.data import load_opsd_math, select_problems, write_jsonl  # noqa: E402
from opsd_ablation.modeling import load_tokenizer  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--override", nargs="*", default=[])
    args = ap.parse_args()
    cfg = load_config(args.config, args.override)

    tok = load_tokenizer(cfg["model"]["path"])
    rows = load_opsd_math(cfg["data"]["opsd_dir"])
    kept = select_problems(rows, tok, cfg)
    write_jsonl(cfg["data"]["problems_file"], kept)
    print(f"loaded {len(rows)} problems, kept {len(kept)} -> {cfg['data']['problems_file']}")
    if len(kept) < cfg["data"]["num_problems"]:
        print("WARNING: fewer problems than requested; relax the length limits or lower num_problems")


if __name__ == "__main__":
    main()
