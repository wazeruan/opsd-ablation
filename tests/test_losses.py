import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from opsd_ablation.grading import extract_boxed, is_correct  # noqa: E402
from opsd_ablation.losses import hard_ce, soft_divergence, teacher_top1  # noqa: E402


def _logits(T=7, V=11, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(T, V, generator=g)


def test_forward_kl_matches_manual():
    s, t = _logits(seed=0), _logits(seed=1)
    ps, pt = F.log_softmax(s, -1), F.log_softmax(t, -1)
    manual = (pt.exp() * (pt - ps)).sum(-1)
    assert torch.allclose(soft_divergence(s, t, "forward_kl"), manual, atol=1e-6)


def test_reverse_kl_matches_manual():
    s, t = _logits(seed=0), _logits(seed=1)
    ps, pt = F.log_softmax(s, -1), F.log_softmax(t, -1)
    manual = (ps.exp() * (ps - pt)).sum(-1)
    assert torch.allclose(soft_divergence(s, t, "reverse_kl"), manual, atol=1e-6)


def test_jsd_is_symmetric_at_half_and_bounded():
    s, t = _logits(seed=0), _logits(seed=1)
    a = soft_divergence(s, t, "jsd", beta=0.5)
    b = soft_divergence(t, s, "jsd", beta=0.5)
    assert torch.allclose(a, b, atol=1e-6)
    assert (a >= -1e-7).all() and (a <= torch.log(torch.tensor(2.0)) + 1e-6).all()


def test_divergence_zero_when_equal():
    s = _logits()
    for kind in ("forward_kl", "reverse_kl", "jsd"):
        assert soft_divergence(s, s.clone(), kind).abs().max() < 1e-6


def test_chunking_does_not_change_values_or_grads():
    s, t = _logits(T=13, seed=0), _logits(T=13, seed=1)
    grads = []
    for chunk in (512, 4):
        x = s.clone().requires_grad_(True)
        soft_divergence(x, t, "forward_kl", chunk_size=chunk).sum().backward()
        grads.append(x.grad)
    assert torch.allclose(grads[0], grads[1], atol=1e-6)


def test_forward_kl_gradient_is_ps_minus_pt():
    s, t = _logits(seed=0), _logits(seed=1)
    x = s.clone().requires_grad_(True)
    soft_divergence(x, t, "forward_kl").sum().backward()
    expected = F.softmax(s, -1) - F.softmax(t, -1)
    assert torch.allclose(x.grad, expected, atol=1e-6)


def test_teacher_gets_no_gradient():
    s, t = _logits(seed=0), _logits(seed=1).requires_grad_(True)
    x = s.clone().requires_grad_(True)
    soft_divergence(x, t, "forward_kl").sum().backward()
    assert t.grad is None


def test_hard_ce_and_top1():
    s, t = _logits(seed=0), _logits(seed=1)
    y = teacher_top1(t)
    assert torch.equal(y, t.argmax(-1))
    assert torch.allclose(hard_ce(s, y, chunk_size=3), F.cross_entropy(s, y, reduction="none"), atol=1e-6)


def test_grading():
    assert extract_boxed(r"so \boxed{\frac{1}{2}} done") == r"\frac{1}{2}"
    assert extract_boxed(r"\boxed{a{b}c} then \boxed{7}") == "7"
    assert is_correct(r"answer \boxed{7}", "7")
    assert is_correct(r"\boxed{\dfrac{1}{2}}", r"\frac{1}{2}")
    assert not is_correct(r"\boxed{8}", "7")
    assert not is_correct("no box", "7")
