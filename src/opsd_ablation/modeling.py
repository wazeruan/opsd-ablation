"""Model loading, LoRA, the self-teacher context, and response-aligned logits."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def pick_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_tokenizer(path: str):
    tok = AutoTokenizer.from_pretrained(path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_policy(cfg: dict, device: torch.device, adapter_path: str | None = None):
    """Base model + LoRA. The frozen teacher is the same weights with the adapter disabled."""
    from peft import LoraConfig, PeftModel, get_peft_model

    mcfg = cfg["model"]
    dtype = getattr(torch, mcfg.get("dtype", "bfloat16")) if device.type == "cuda" else torch.float32
    kwargs = {"dtype": dtype}
    if device.type == "cuda" and mcfg.get("attn_implementation"):
        kwargs["attn_implementation"] = mcfg["attn_implementation"]
    model = AutoModelForCausalLM.from_pretrained(mcfg["path"], **kwargs).to(device)

    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path, is_trainable=True)
    else:
        lcfg = cfg["lora"]
        model = get_peft_model(
            model,
            LoraConfig(
                r=lcfg["r"],
                lora_alpha=lcfg["alpha"],
                lora_dropout=lcfg.get("dropout", 0.0),
                target_modules=lcfg["target_modules"],
                task_type="CAUSAL_LM",
            ),
        )
    if cfg["train"].get("gradient_checkpointing", True):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model.config.use_cache = False
    return model


@contextmanager
def teacher_context(model, mode: str):
    """Run the self-teacher.

    frozen : the initial model (LoRA adapter disabled) — OPSD's `--fixed_teacher`.
    live   : the current student weights (adapter enabled).
    Always under no_grad; the teacher is never trained.
    """
    if mode not in ("frozen", "live"):
        raise ValueError(f"teacher_mode must be frozen|live, got {mode}")
    ctx = model.disable_adapter() if mode == "frozen" else nullcontext()
    with torch.no_grad(), ctx:
        yield


def response_logits(model, prompt_ids: list[int], response_ids: list[int], device) -> torch.Tensor:
    """Logits that predict each response token, shape (len(response_ids), V).

    Position p of the output predicts token p+1 of the input, so the slice starts at
    len(prompt) - 1. Student and teacher use different prompts but the SAME response
    ids, which keeps their per-token distributions aligned.
    """
    ids = torch.tensor([prompt_ids + response_ids], device=device)
    logits = model(input_ids=ids).logits[0]
    start = len(prompt_ids) - 1
    return logits[start : start + len(response_ids)]
