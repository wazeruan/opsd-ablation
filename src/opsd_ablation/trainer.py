"""One training loop for all five cells.

Every cell sees the same problems in the same order (same seed), the same number of
optimizer steps, and the same token-mean loss normalization. Cells differ only in:
  * where the response tokens come from  (fixed trace vs. a fresh student rollout), and
  * what target each token is trained on (one-hot vs. the teacher's full distribution).
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from . import CELLS
from .data import problem_stream, read_jsonl
from .grading import is_correct
from .losses import hard_ce, soft_divergence, teacher_top1
from .modeling import load_policy, load_tokenizer, pick_device, response_logits, teacher_context
from .prompts import student_prompt, teacher_prompt


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _eos_ids(model, tok) -> list[int]:
    eos = getattr(model.generation_config, "eos_token_id", None)
    if eos is None:
        eos = tok.eos_token_id
    return list(eos) if isinstance(eos, (list, tuple)) else [eos]


def _lr_lambda(scheduler: str, warmup: int, total: int):
    def fn(step: int) -> float:
        if warmup and step < warmup:
            return (step + 1) / warmup
        if scheduler == "constant":
            return 1.0
        progress = (step - warmup) / max(1, total - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return fn


@torch.no_grad()
def generate_rollouts(model, tok, prompts_ids: list[list[int]], tcfg: dict, eos_ids: list[int], device):
    """Sample one response per prompt from the CURRENT student (adapter enabled)."""
    model.eval()
    out_responses: list[list[int]] = []
    bs = tcfg["rollout_batch_size"]
    pad = tok.pad_token_id
    for i in range(0, len(prompts_ids), bs):
        chunk = prompts_ids[i : i + bs]
        width = max(len(p) for p in chunk)
        input_ids = torch.tensor([[pad] * (width - len(p)) + p for p in chunk], device=device)
        attn = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in chunk], device=device)
        gen = model.generate(
            input_ids=input_ids,
            attention_mask=attn,
            do_sample=True,
            temperature=tcfg["rollout_temperature"],
            top_p=tcfg.get("rollout_top_p", 1.0),
            top_k=tcfg.get("rollout_top_k", 0),  # 0 disables top-k (overrides the model's default)
            max_new_tokens=tcfg["max_response_tokens"],
            pad_token_id=pad,
            eos_token_id=eos_ids,
            use_cache=True,
        )
        for row in gen[:, width:].tolist():
            resp = []
            for t in row:
                resp.append(t)
                if t in eos_ids:
                    break
            # Strip right padding if the model never emitted EOS (truncated rollout).
            while resp and resp[-1] == pad and pad not in eos_ids:
                resp.pop()
            out_responses.append(resp)
    model.train()
    return out_responses


def train(cfg: dict, cell: str, seed: int, out_dir: str | Path) -> None:
    if cell not in CELLS:
        raise ValueError(f"cell must be one of {list(CELLS)}")
    spec = CELLS[cell]
    tcfg = cfg["train"]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "config.json", "w") as f:
        json.dump({"cell": cell, "seed": seed, **cfg}, f, indent=2)

    set_seed(seed)
    device = pick_device()
    tok = load_tokenizer(cfg["model"]["path"])
    model = load_policy(cfg, device)
    model.train()
    eos_ids = _eos_ids(model, tok)
    think = cfg["model"].get("enable_thinking", False)

    rows = read_jsonl(cfg["data"]["train_file"])
    if spec["traces"] == "rewrite":
        missing = [r["id"] for r in rows if not r.get("rewrite")]
        if missing:
            raise ValueError(f"{len(missing)} rows lack a rewrite; run scripts/rewrite_traces.py first")
    stream = problem_stream(rows, seed=tcfg.get("data_seed", 0))

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=float(tcfg["lr"]), weight_decay=tcfg.get("weight_decay", 0.0))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, _lr_lambda(tcfg.get("scheduler", "cosine"), tcfg.get("warmup_steps", 0), tcfg["max_steps"])
    )

    prompt_cache: dict[str, tuple[list[int], list[int]]] = {}

    def prompts_for(ex: dict) -> tuple[list[int], list[int]]:
        if ex["id"] not in prompt_cache:
            s = tok(student_prompt(tok, ex["problem"], think), add_special_tokens=False).input_ids
            t = tok(teacher_prompt(tok, ex["problem"], ex["reference"], think), add_special_tokens=False).input_ids
            prompt_cache[ex["id"]] = (s, t)
        return prompt_cache[ex["id"]]

    needs_teacher = spec["signal"] == "soft" or spec["policy"] == "on"
    max_resp = tcfg["max_response_tokens"]
    log_f = open(out_dir / "metrics.jsonl", "a")
    t0 = time.time()

    for step in range(tcfg["max_steps"]):
        batch = [next(stream) for _ in range(tcfg["problems_per_step"])]
        stats: dict = {}

        # ---- 1. response tokens: fixed trace (A, B, E) or fresh student rollout (C, D)
        if spec["policy"] == "on":
            responses = generate_rollouts(
                model, tok, [prompts_for(ex)[0] for ex in batch], tcfg, eos_ids, device
            )
            texts = tok.batch_decode(responses, skip_special_tokens=True)
            stats["rollout_acc"] = float(np.mean([is_correct(t, ex["answer"]) for t, ex in zip(texts, batch)]))
            stats["rollout_truncated"] = float(np.mean([(not r or r[-1] not in eos_ids) for r in responses]))
        else:
            field = "rewrite" if spec["traces"] == "rewrite" else "reference"
            responses = []
            for ex in batch:
                ids = tok(ex[field], add_special_tokens=False).input_ids[: max_resp - 1]
                responses.append(ids + [eos_ids[0]])
        stats["resp_len"] = float(np.mean([len(r) for r in responses]))

        # ---- 2. per-token loss, normalized by ALL supervised tokens in this step
        n_tokens = sum(len(r) for r in responses)
        opt.zero_grad(set_to_none=True)
        loss_total = 0.0
        for ex, resp in zip(batch, responses):
            if not resp:
                continue
            s_ids, t_ids = prompts_for(ex)
            if needs_teacher:
                with teacher_context(model, tcfg["teacher_mode"]):
                    t_logits = response_logits(model, t_ids, resp, device)
            s_logits = response_logits(model, s_ids, resp, device)

            if spec["signal"] == "soft":  # B, D
                per_tok = soft_divergence(
                    s_logits, t_logits,
                    kind=tcfg["divergence"], beta=tcfg.get("jsd_beta", 0.5),
                    temperature=tcfg.get("kd_temperature", 1.0), elem_clip=tcfg.get("elem_clip"),
                    chunk_size=tcfg.get("loss_chunk_size", 512),
                )
            elif spec["policy"] == "on":  # C
                per_tok = hard_ce(s_logits, teacher_top1(t_logits), tcfg.get("loss_chunk_size", 512))
            else:  # A, E
                per_tok = hard_ce(s_logits, torch.tensor(resp, device=device), tcfg.get("loss_chunk_size", 512))

            loss = per_tok.sum() / n_tokens
            loss.backward()
            loss_total += loss.item()
            del s_logits, per_tok, loss
            if needs_teacher:
                del t_logits

        grad_norm = torch.nn.utils.clip_grad_norm_(params, tcfg.get("max_grad_norm", 1.0))
        opt.step()
        sched.step()

        record = {
            "step": step + 1, "loss": loss_total, "n_tokens": n_tokens,
            "grad_norm": float(grad_norm), "lr": sched.get_last_lr()[0],
            "elapsed_s": round(time.time() - t0, 1), **stats,
        }
        log_f.write(json.dumps(record) + "\n")
        log_f.flush()
        if (step + 1) % tcfg.get("log_every", 1) == 0:
            print(json.dumps(record), flush=True)
        if tcfg.get("save_every") and (step + 1) % tcfg["save_every"] == 0:
            model.save_pretrained(out_dir / f"checkpoint-{step + 1}")

    model.save_pretrained(out_dir / "final")
    log_f.close()
