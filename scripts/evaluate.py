"""Step 4: evaluate the base model and trained adapters with vLLM.

Reports avg@k (mean accuracy over k samples per problem) and pass@k for each benchmark.

    # every final adapter under a run, plus the base model
    python scripts/evaluate.py --config configs/qwen3_4b.yaml --runs_dir runs/qwen3_4b --include_base
    # specific adapters
    python scripts/evaluate.py --config configs/qwen3_4b.yaml --adapters runs/qwen3_4b/D_seed0/final
"""

import argparse
import glob
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from opsd_ablation.config import load_config  # noqa: E402
from opsd_ablation.data import read_jsonl  # noqa: E402
from opsd_ablation.grading import is_correct  # noqa: E402
from opsd_ablation.modeling import load_tokenizer  # noqa: E402
from opsd_ablation.prompts import student_prompt  # noqa: E402


def load_benchmark(name: str, data_root: str) -> list[dict]:
    import pandas as pd

    if name == "math500":
        rows = read_jsonl(os.path.join(data_root, "MATH-500", "test.jsonl"))
    elif name == "aime24":
        files = glob.glob(os.path.join(data_root, "aime_2024", "**", "*.parquet"), recursive=True)
        rows = pd.read_parquet(files[0]).to_dict("records")
    elif name == "aime25":
        rows = read_jsonl(os.path.join(data_root, "aime25", "test.jsonl"))
    else:
        raise ValueError(f"unknown benchmark {name}")
    return [{"problem": r["problem"], "answer": str(r["answer"])} for r in rows]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--override", nargs="*", default=[])
    ap.add_argument("--adapters", nargs="*", default=[])
    ap.add_argument("--runs_dir", default=None, help="evaluate <runs_dir>/*/<checkpoint_name>")
    ap.add_argument("--checkpoint_name", default="final")
    ap.add_argument("--include_base", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--limit", type=int, default=None, help="first N problems per benchmark (pilot runs)")
    args = ap.parse_args()
    cfg = load_config(args.config, args.override)
    ecfg = cfg["eval"]

    adapters = list(args.adapters)
    if args.runs_dir:
        adapters += sorted(glob.glob(os.path.join(args.runs_dir, "*", args.checkpoint_name)))
    targets = (["base"] if args.include_base else []) + adapters
    if not targets:
        raise SystemExit("nothing to evaluate: pass --adapters, --runs_dir or --include_base")

    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    tok = load_tokenizer(cfg["model"]["path"])
    think = cfg["model"].get("enable_thinking", False)
    llm = LLM(
        model=cfg["model"]["path"],
        dtype=cfg["model"].get("dtype", "bfloat16"),
        attention_config={"backend": b} if (b := cfg["model"].get("vllm_attention_backend")) else None,
        enable_lora=bool(adapters),
        max_lora_rank=cfg["lora"]["r"],
        gpu_memory_utilization=ecfg.get("gpu_memory_utilization", 0.9),
        max_model_len=ecfg.get("max_model_len", 8192),
        seed=ecfg.get("seed", 0),
    )
    benchmarks = {b: load_benchmark(b, cfg["data"]["eval_dir"])[: args.limit] for b in ecfg["benchmarks"]}

    out_path = Path(args.out or os.path.join(args.runs_dir or "runs", f"eval_{args.checkpoint_name}.jsonl"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    for li, target in enumerate(targets):
        lora = None if target == "base" else LoRARequest(f"a{li}", li + 1, target)
        result = {"target": target}
        for bname, rows in benchmarks.items():
            k = ecfg["n_samples"][bname]
            sp = SamplingParams(
                n=k, temperature=ecfg["temperature"], top_p=ecfg["top_p"],
                top_k=ecfg.get("top_k", -1), max_tokens=ecfg["max_tokens"],
            )  # no per-request seed (slow in vLLM V1); LLM(seed=...) seeds the engine
            prompts = [student_prompt(tok, r["problem"], think) for r in rows]
            outs = llm.generate(prompts, sp, lora_request=lora)
            per_problem = [[is_correct(c.text, r["answer"]) for c in o.outputs] for r, o in zip(rows, outs)]
            result[bname] = {
                f"avg@{k}": 100 * sum(sum(p) / len(p) for p in per_problem) / len(per_problem),
                f"pass@{k}": 100 * sum(any(p) for p in per_problem) / len(per_problem),
                "n_problems": len(rows),
            }
        print(json.dumps(result), flush=True)
        with open(out_path, "a") as f:
            f.write(json.dumps(result) + "\n")
    print(f"results appended to {out_path}")


if __name__ == "__main__":
    main()
