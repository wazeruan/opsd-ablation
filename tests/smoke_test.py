"""CPU smoke test: a tiny randomly initialized Qwen3 runs 2 steps of every cell.

Needs the Qwen3 tokenizer (downloaded once from the Hub, or point --tokenizer at a local copy).
Checks shapes, the student/teacher alignment, that only LoRA weights change, and that the
frozen teacher really is the initial model.

    python tests/smoke_test.py
"""

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from opsd_ablation.config import load_config  # noqa: E402
from opsd_ablation.data import write_jsonl  # noqa: E402
from opsd_ablation.modeling import load_policy, pick_device, response_logits, teacher_context  # noqa: E402
from opsd_ablation.trainer import train  # noqa: E402


def build_tiny_model(tokenizer_id: str, out: Path) -> None:
    from transformers import AutoTokenizer, GenerationConfig, Qwen3Config, Qwen3ForCausalLM

    tok = AutoTokenizer.from_pretrained(tokenizer_id)
    cfg = Qwen3Config(
        vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=4096,
        tie_word_embeddings=True,
    )
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(cfg)
    model.generation_config = GenerationConfig(eos_token_id=[tok.convert_tokens_to_ids("<|im_end|>")])
    model.save_pretrained(out)
    tok.save_pretrained(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-0.6B")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    work = Path(tempfile.mkdtemp(prefix="opsd_smoke_"))
    model_dir = work / "tiny-qwen3"
    build_tiny_model(args.tokenizer, model_dir)

    rows = [
        {"id": f"p{i}", "problem": f"What is {i} + {i}?", "answer": str(2 * i),
         "reference": f"We add {i} and {i} to get \\boxed{{{2 * i}}}.",
         "rewrite": f"Adding the two numbers gives {2 * i}, so the answer is \\boxed{{{2 * i}}}."}
        for i in range(1, 6)
    ]
    write_jsonl(work / "train.jsonl", rows)

    overrides = [
        f"model.path={model_dir}", f"data.train_file={work / 'train.jsonl'}",
        "train.max_steps=2", "train.problems_per_step=3", "train.rollout_batch_size=2",
        "train.max_response_tokens=12", "train.loss_chunk_size=5", "train.save_every=0",
        "train.lr=1e-3", "train.max_grad_norm=1.0", "train.gradient_checkpointing=true",
    ]
    cfg = load_config(root / "configs" / "base.yaml", overrides)

    # 1) Alignment: response_logits row j must equal the full-sequence logits that predict token j.
    device = pick_device()
    model = load_policy(cfg, device)
    model.eval()
    prompt, resp = [10, 11, 12, 13], [20, 21, 22]
    with torch.no_grad():
        full = model(input_ids=torch.tensor([prompt + resp], device=device)).logits[0]
        sliced = response_logits(model, prompt, resp, device)
    assert sliced.shape[0] == len(resp)
    assert torch.allclose(sliced, full[len(prompt) - 1 : len(prompt) - 1 + len(resp)])

    # 2) Frozen teacher == base model; live teacher == adapted model once LoRA B is non-zero.
    for n, p in model.named_parameters():
        if "lora_B" in n:
            torch.nn.init.normal_(p, std=0.5)
    with torch.no_grad():
        adapted = response_logits(model, prompt, resp, device)
        with teacher_context(model, "frozen"):
            frozen = response_logits(model, prompt, resp, device)
        with teacher_context(model, "live"):
            live = response_logits(model, prompt, resp, device)
    assert torch.allclose(live, adapted) and not torch.allclose(frozen, adapted)
    with torch.no_grad():
        base = model.get_base_model()
        with model.disable_adapter():
            ref = base(input_ids=torch.tensor([prompt + resp], device=device)).logits[0][len(prompt) - 1 : len(prompt) + 2]
    assert torch.allclose(frozen, ref)
    print("alignment + teacher checks passed")

    # 3) Two steps of every cell.
    for cell in "ABCDE":
        out = work / "runs" / f"{cell}_seed0"
        train(cfg, cell, 0, out)
        logs = [json.loads(line) for line in open(out / "metrics.jsonl")]
        assert len(logs) == 2 and all(torch.isfinite(torch.tensor(r["loss"])) for r in logs), logs
        assert (out / "final" / "adapter_config.json").exists()
        print(f"cell {cell}: ok  loss={[round(r['loss'], 4) for r in logs]}  resp_len={logs[-1]['resp_len']}")

    # 4) Resume: 4 uninterrupted steps must match 3 steps + SIGUSR1 stop + --resume for step 4.
    import signal

    import opsd_ablation.trainer as T

    rcfg = load_config(root / "configs" / "base.yaml", overrides + ["train.max_steps=4"])
    pps = rcfg["train"]["problems_per_step"]
    orig_resp_logits = T.response_logits
    for cell in "AD":
        straight = work / "resume" / f"{cell}_straight"
        train(rcfg, cell, 0, straight)

        # A makes one response_logits call per problem, D two (teacher + student).
        # Raise SIGUSR1 at the first call of step 3: the trainer finishes step 3, saves, stops.
        calls = {"n": 0}
        trigger = 2 * pps * (2 if cell == "D" else 1) + 1

        def counting(*a, **k):
            calls["n"] += 1
            if calls["n"] == trigger:
                signal.raise_signal(signal.SIGUSR1)
            return orig_resp_logits(*a, **k)

        split = work / "resume" / f"{cell}_split"
        T.response_logits = counting
        try:
            train(rcfg, cell, 0, split)
            raise AssertionError("expected Preempted")
        except T.Preempted:
            pass
        finally:
            T.response_logits = orig_resp_logits
        n_lines = len(open(split / "metrics.jsonl").readlines())
        assert (split / "state" / "trainer_state.pt").exists() and n_lines == 3, n_lines

        train(rcfg, cell, 0, split, resume=True)
        a = [json.loads(ln) for ln in open(straight / "metrics.jsonl")]
        b = [json.loads(ln) for ln in open(split / "metrics.jsonl")]
        assert [r["step"] for r in b] == [1, 2, 3, 4], [r["step"] for r in b]
        # CPU fp32 is bit-reproducible; CUDA bf16 kernels can differ in the last bits.
        tol = 1e-5 if device.type == "cpu" else 1e-2 * max(1e-3, abs(a[-1]["loss"]))
        for ra, rb in zip(a, b):
            assert abs(ra["loss"] - rb["loss"]) <= tol, (cell, ra, rb, tol)
        assert not (split / "state").exists() and (split / "final" / "adapter_config.json").exists()
        try:
            train(rcfg, cell, 0, split)
            raise AssertionError("expected FileExistsError when reusing a run directory")
        except FileExistsError:
            pass
        print(f"resume {cell}: ok (step-4 loss matches an uninterrupted run)")

    # 5) A non-finite loss must stop the run.
    orig_hard_ce = T.hard_ce
    T.hard_ce = lambda *a, **k: orig_hard_ce(*a, **k) * float("nan")
    try:
        train(rcfg, "A", 0, work / "nan_run")
        raise AssertionError("expected NonFiniteError")
    except T.NonFiniteError:
        print("nan guard: ok")
    finally:
        T.hard_ce = orig_hard_ce

    shutil.rmtree(work)
    print("smoke test passed")


if __name__ == "__main__":
    main()
