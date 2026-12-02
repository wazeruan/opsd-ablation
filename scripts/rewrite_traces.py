"""Step 2: self-rewritten traces for cells A and B, and the final training set.

The base model, given the problem AND the verified reference (the exact teacher prompt
used in training), writes its own solution. A rewrite is kept only if it
  * reaches the gold answer,
  * ends with EOS (not truncated) within `max_response_tokens`,
  * never mentions the reference (the student will never see one).

Problems without a valid rewrite are dropped from the training file for ALL cells,
so every cell trains on exactly the same problems.

    python scripts/rewrite_traces.py --config configs/qwen3_4b.yaml
"""

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from opsd_ablation.config import load_config  # noqa: E402
from opsd_ablation.data import read_jsonl, write_jsonl  # noqa: E402
from opsd_ablation.grading import is_correct  # noqa: E402
from opsd_ablation.modeling import load_tokenizer  # noqa: E402
from opsd_ablation.prompts import mentions_reference, teacher_prompt  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--override", nargs="*", default=[])
    args = ap.parse_args()
    cfg = load_config(args.config, args.override)
    rcfg, dcfg = cfg["rewrite"], cfg["data"]

    from vllm import LLM, SamplingParams

    tok = load_tokenizer(cfg["model"]["path"])
    rows = read_jsonl(dcfg["problems_file"])
    think = cfg["model"].get("enable_thinking", False)
    prompts = [teacher_prompt(tok, r["problem"], r["reference"], think) for r in rows]

    llm = LLM(
        model=cfg["model"]["path"],
        dtype=cfg["model"].get("dtype", "bfloat16"),
        attention_config={"backend": b} if (b := cfg["model"].get("vllm_attention_backend")) else None,
        gpu_memory_utilization=rcfg.get("gpu_memory_utilization", 0.9),
        max_model_len=rcfg.get("max_model_len", 8192),
        seed=rcfg.get("seed", 0),
    )
    sp = SamplingParams(
        n=rcfg["n_samples"],
        temperature=rcfg["temperature"],
        top_p=rcfg.get("top_p", 1.0),
        top_k=rcfg.get("top_k", -1) or -1,
        max_tokens=dcfg["max_response_tokens"] - 1,  # leave room for EOS in training
        # No per-request seed: vLLM V1 samples seeded requests one by one (~1 tok/s per sequence
        # on an H100). LLM(seed=...) above already seeds the engine.
    )
    outputs = llm.generate(prompts, sp)

    rng = random.Random(rcfg.get("seed", 0))
    final, reasons = [], {"wrong": 0, "truncated": 0, "mentions_ref": 0}
    for row, out in zip(rows, outputs):
        valid = []
        for c in out.outputs:
            if c.finish_reason != "stop":
                reasons["truncated"] += 1
            elif mentions_reference(c.text):
                reasons["mentions_ref"] += 1
            elif not is_correct(c.text, row["answer"]):
                reasons["wrong"] += 1
            else:
                valid.append(c.text.strip())
        if valid:
            final.append({**row, "rewrite": rng.choice(valid), "n_valid_rewrites": len(valid)})

    write_jsonl(dcfg["train_file"], final)
    n = len(rows) * rcfg["n_samples"]
    print(f"rejected samples: {reasons} of {n}")
    print(f"kept {len(final)}/{len(rows)} problems with >=1 valid rewrite -> {dcfg['train_file']}")


if __name__ == "__main__":
    main()
