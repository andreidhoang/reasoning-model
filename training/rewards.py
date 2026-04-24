"""Rule-based rewards for math-reasoning RL on GSM8K.

No learned reward model — two simple heuristics composed linearly:
  format   — rewards the <think>...</think> + \\boxed{} structure
  accuracy — rewards the boxed number matching the ground truth

DeepSeek-R1 showed this is enough to bootstrap reasoning on verifiable tasks.
"""
from __future__ import annotations

import re

_BOXED_RE = re.compile(r"\\boxed\{([^{}]*)\}")
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")


def format_reward(text: str) -> float:
    """0.0 / 0.5 / 1.0 — half credit for each of <think>...</think> and \\boxed{}."""
    has_think = bool(_THINK_RE.search(text))
    has_boxed = bool(_BOXED_RE.search(text))
    return 0.5 * float(has_think) + 0.5 * float(has_boxed)


def _normalize_number(s: str) -> str | None:
    s = s.strip().replace(",", "").rstrip(".")
    m = _NUM_RE.search(s)
    return m.group(0) if m else None


def accuracy_reward(text: str, gold: str) -> float:
    """1.0 iff the first \\boxed{} in `text` normalizes to the same number as `gold`."""
    m = _BOXED_RE.search(text)
    if not m:
        return 0.0
    pred = _normalize_number(m.group(1))
    g = _normalize_number(gold)
    if pred is None or g is None:
        return 0.0
    try:
        return 1.0 if abs(float(pred) - float(g)) < 1e-6 else 0.0
    except ValueError:
        return 0.0


def compose_rewards(
    text: str,
    gold: str,
    *,
    w_format: float = 0.2,
    w_acc: float = 1.0,
) -> dict:
    f = format_reward(text)
    a = accuracy_reward(text, gold)
    return {"format": f, "accuracy": a, "total": w_format * f + w_acc * a}
