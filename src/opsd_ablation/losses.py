"""Per-token training signals for the four cells.

All functions take logits already aligned to the response tokens, shape (T, V), and
return a per-token loss of shape (T,). The caller sums over tokens and divides by the
total number of supervised tokens in the optimizer step, so every cell uses the same
token-mean normalization.

Divergence naming (P_T = teacher, P_S = student, both over the full vocabulary):
    forward_kl : KL(P_T || P_S) = sum_v P_T (log P_T - log P_S)   [OPSD default, GKD beta=0]
    reverse_kl : KL(P_S || P_T) = sum_v P_S (log P_S - log P_T)   [GKD beta=1]
    jsd        : beta * KL(P_T || M) + (1 - beta) * KL(P_S || M),
                 M = beta * P_T + (1 - beta) * P_S                  [GKD generalized JSD]
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def _divergence_chunk(
    s_logits: torch.Tensor,
    t_logits: torch.Tensor,
    kind: str,
    beta: float,
    temperature: float,
    elem_clip: float | None,
) -> torch.Tensor:
    s = F.log_softmax(s_logits.float() / temperature, dim=-1)
    t = F.log_softmax(t_logits.float() / temperature, dim=-1)
    if kind == "forward_kl":
        elem = t.exp() * (t - s)
    elif kind == "reverse_kl":
        elem = s.exp() * (s - t)
    elif kind == "jsd":
        if not 0.0 < beta < 1.0:
            raise ValueError("jsd needs 0 < beta < 1; use forward_kl / reverse_kl for the endpoints")
        m = torch.logsumexp(torch.stack([t + math.log(beta), s + math.log1p(-beta)]), dim=0)
        elem = beta * t.exp() * (t - m) + (1.0 - beta) * s.exp() * (s - m)
    else:
        raise ValueError(f"unknown divergence: {kind}")
    if elem_clip is not None:
        # Same element-wise clipping as OPSD's `jsd_token_clip` (applied per vocab entry).
        elem = elem.clamp(max=elem_clip)
    return elem.sum(dim=-1)


def soft_divergence(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    kind: str = "forward_kl",
    beta: float = 0.5,
    temperature: float = 1.0,
    elem_clip: float | None = None,
    chunk_size: int = 512,
) -> torch.Tensor:
    """Full-vocabulary divergence per token (cells B and D).

    Positions are processed in chunks under activation checkpointing, so the float32
    (chunk, V) intermediates are recomputed in backward instead of kept for the whole
    sequence. Gradients flow only into `student_logits`.
    """
    teacher_logits = teacher_logits.detach()
    out = []
    for i in range(0, student_logits.shape[0], chunk_size):
        s_c = student_logits[i : i + chunk_size]
        t_c = teacher_logits[i : i + chunk_size]
        if torch.is_grad_enabled() and s_c.requires_grad:
            out.append(
                checkpoint(
                    _divergence_chunk, s_c, t_c, kind, beta, temperature, elem_clip,
                    use_reentrant=False,
                )
            )
        else:
            out.append(_divergence_chunk(s_c, t_c, kind, beta, temperature, elem_clip))
    return torch.cat(out)


def hard_ce(student_logits: torch.Tensor, targets: torch.Tensor, chunk_size: int = 512) -> torch.Tensor:
    """Cross-entropy to a single target token per position (cells A, C, E)."""
    out = []
    for i in range(0, student_logits.shape[0], chunk_size):
        s_c = student_logits[i : i + chunk_size]
        y_c = targets[i : i + chunk_size]
        if torch.is_grad_enabled() and s_c.requires_grad:
            out.append(checkpoint(_ce_chunk, s_c, y_c, use_reentrant=False))
        else:
            out.append(_ce_chunk(s_c, y_c))
    return torch.cat(out)


def _ce_chunk(s_logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(s_logits.float(), targets, reduction="none")


def teacher_top1(teacher_logits: torch.Tensor) -> torch.Tensor:
    """Cell C target: the teacher's most likely next token at each student prefix."""
    return teacher_logits.detach().argmax(dim=-1)
