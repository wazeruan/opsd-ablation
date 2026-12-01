"""Step 5: aggregate eval results over seeds and compute the 2x2 factorial effects.

    python scripts/summarize.py runs/qwen3_4b/eval_final.jsonl

Effects (positive = the factor helps), averaged over the two levels of the other factor:
    on-policy effect   = ((C - A) + (D - B)) / 2
    soft-signal effect = ((B - A) + (D - C)) / 2
    interaction        = (D - C) - (B - A)   # does soft help more on-policy than off-policy?
    style effect       = A - E               # self-rewritten vs original reference traces
"""

import argparse
import json
import re
from collections import defaultdict
from statistics import mean, stdev


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("eval_file")
    ap.add_argument("--metric_prefix", default="avg@")
    args = ap.parse_args()

    scores: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    with open(args.eval_file) as f:
        for line in f:
            r = json.loads(line)
            m = re.search(r"/([A-E])_seed(\d+)/", r["target"] + "/")
            cell = "base" if r["target"] == "base" else (m.group(1) if m else r["target"])
            for bench, vals in r.items():
                if not isinstance(vals, dict):
                    continue
                key = next(k for k in vals if k.startswith(args.metric_prefix))
                scores[cell][bench].append(vals[key])
    benches = sorted({b for c in scores.values() for b in c if b != "avg"})
    for cell in scores:
        n = min(len(scores[cell][b]) for b in benches)
        scores[cell]["avg"] = [mean(scores[cell][b][i] for b in benches) for i in range(n)]

    def fmt(vals: list[float]) -> str:
        return f"{mean(vals):.2f} ± {stdev(vals):.2f}" if len(vals) > 1 else f"{mean(vals):.2f}"

    cols = benches + ["avg"]
    print("| cell | n | " + " | ".join(cols) + " |")
    print("|---" * (len(cols) + 2) + "|")
    for cell in ["base", "E", "A", "B", "C", "D"]:
        if cell in scores:
            print(f"| {cell} | {len(scores[cell]['avg'])} | " + " | ".join(fmt(scores[cell][c]) for c in cols) + " |")

    if all(c in scores for c in "ABCD"):
        m = {c: mean(scores[c]["avg"]) for c in "ABCDE" if c in scores}
        print("\nFactorial effects on the benchmark average (points):")
        print(f"  on-policy effect   {((m['C'] - m['A']) + (m['D'] - m['B'])) / 2:+.2f}")
        print(f"  soft-signal effect {((m['B'] - m['A']) + (m['D'] - m['C'])) / 2:+.2f}")
        print(f"  interaction        {(m['D'] - m['C']) - (m['B'] - m['A']):+.2f}")
        if "E" in m:
            print(f"  style (A - E)      {m['A'] - m['E']:+.2f}")


if __name__ == "__main__":
    main()
