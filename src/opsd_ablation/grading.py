"""Answer extraction and checking for math problems."""

from __future__ import annotations

import re

try:  # Hugging Face's math-verify handles LaTeX equivalence (fractions, sets, ...).
    from math_verify import parse as _mv_parse
    from math_verify import verify as _mv_verify

    _HAS_MATH_VERIFY = True
except ImportError:  # pragma: no cover
    _HAS_MATH_VERIFY = False


def extract_boxed(text: str) -> str | None:
    """Return the content of the last \\boxed{...} (or \\fbox{...}), handling nested braces."""
    if not text:
        return None
    idx = max(text.rfind("\\boxed"), text.rfind("\\fbox"))
    if idx < 0:
        return None
    i = text.find("{", idx)
    if i < 0:
        return None
    depth = 0
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i + 1 : j].strip()
    return None


def _normalize(s: str) -> str:
    s = s.strip().strip("$").strip()
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = s.replace("\\left", "").replace("\\right", "").replace("\\!", "")
    s = s.replace("dfrac", "frac").replace("tfrac", "frac")
    s = re.sub(r"\s+", "", s)
    s = s.rstrip(".")
    return s


def is_correct(prediction_text: str, gold_answer: str) -> bool:
    """True if the last boxed answer in `prediction_text` matches `gold_answer`."""
    pred = extract_boxed(prediction_text)
    if pred is None or gold_answer is None:
        return False
    gold = str(gold_answer)
    if _normalize(pred) == _normalize(gold):
        return True
    if _HAS_MATH_VERIFY:
        try:
            g = _mv_parse("$" + gold + "$")
            p = _mv_parse("$" + pred + "$")
            return bool(_mv_verify(g, p))
        except Exception:
            return False
    return False
