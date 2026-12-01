"""Training data: the OPSD math set, length filters, JSONL I/O, and a shared problem order.

Source: `siyanzhao/Openthoughts_math_30k_opsd` (the exact set the OPSD paper trains on).
    problem  -> the question
    solution -> verified reference solution. It is BOTH the teacher's privileged context
                and the SFT target of OPSD's own SFT baseline (their sft_train.py), so
                cell E reproduces that baseline.
    Answer   -> gold final answer, used to verify rewrites and rollouts.
"""

from __future__ import annotations

import glob
import json
import os
import random
from pathlib import Path
from typing import Iterator

from .grading import extract_boxed, is_correct


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str | Path, rows: list[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_opsd_math(data_dir: str) -> list[dict]:
    import pandas as pd

    files = sorted(glob.glob(os.path.join(data_dir, "**", "*.parquet"), recursive=True))
    if not files:
        raise FileNotFoundError(f"no parquet files under {data_dir}; run scripts/download_assets.py")
    df = pd.concat([pd.read_parquet(f, columns=["problem", "solution", "Answer"]) for f in files])
    rows = []
    for i, r in enumerate(df.itertuples(index=False)):
        answer = r.Answer.strip() if isinstance(r.Answer, str) else ""
        answer = answer or extract_boxed(r.solution) or ""
        rows.append({"id": f"opsd-{i}", "problem": r.problem, "reference": r.solution, "answer": answer})
    return rows


def select_problems(rows: list[dict], tokenizer, cfg: dict) -> list[dict]:
    """Keep problems whose reference fits the length budget and boxes the gold answer.

    The reference doubles as cell E's SFT target, so it must also fit `max_response_tokens`;
    otherwise E would train on truncated solutions while other cells do not.
    """
    dcfg = cfg["data"]
    limit = min(dcfg["max_reference_tokens"], dcfg["max_response_tokens"] - 1)  # -1 for EOS
    rng = random.Random(dcfg.get("seed", 0))
    rows = list(rows)
    rng.shuffle(rows)
    kept = []
    for r in rows:
        if not r["answer"]:
            continue
        if len(tokenizer(r["reference"], add_special_tokens=False).input_ids) > limit:
            continue
        # The reference must box the same answer as the gold label (~3% of rows do not).
        if not is_correct(r["reference"], r["answer"]):
            continue
        kept.append(r)
        if len(kept) >= dcfg["num_problems"]:
            break
    return kept


def problem_stream(rows: list[dict], seed: int) -> Iterator[dict]:
    """Infinite, seeded, epoch-reshuffled order. Every cell with the same seed sees the
    same problems in the same order, so cells differ only in the training signal."""
    rng = random.Random(seed)
    while True:
        order = list(range(len(rows)))
        rng.shuffle(order)
        for i in order:
            yield rows[i]
