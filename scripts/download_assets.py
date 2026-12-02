"""Download the model and datasets to local folders.

Run this on a node WITH internet (e.g. a login node on Alliance/Compute Canada clusters),
because compute nodes are usually offline. Everything else reads from these folders.

    python scripts/download_assets.py --model Qwen/Qwen3-4B --out assets
"""

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

DATASETS = {
    # training set used by the OPSD paper
    "Openthoughts_math_30k_opsd": ("siyanzhao/Openthoughts_math_30k_opsd", ["data/*.parquet"]),
    # evaluation sets
    "MATH-500": ("HuggingFaceH4/MATH-500", ["test.jsonl"]),
    "aime_2024": ("HuggingFaceH4/aime_2024", ["data/*.parquet"]),
    "aime25": ("math-ai/aime25", ["test.jsonl"]),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", default=None,
                    help="HF model id; repeat for several (default: Qwen/Qwen3-4B)")
    ap.add_argument("--out", default="assets")
    ap.add_argument("--skip_data", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)

    for model_id in args.model or ["Qwen/Qwen3-4B"]:
        dest = out / "models" / model_id.split("/")[-1]
        print(f"model {model_id} -> {dest}")
        snapshot_download(model_id, local_dir=dest, max_workers=1,
                          allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"])

    if not args.skip_data:
        for name, (repo, patterns) in DATASETS.items():
            dest = out / "data" / name
            print(f"dataset {repo} -> {dest}")
            snapshot_download(repo, repo_type="dataset", local_dir=dest, allow_patterns=patterns, max_workers=1)


if __name__ == "__main__":
    main()
