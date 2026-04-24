"""
Split a completion into (thinking, answer) halves using `<think>…</think>` tags.

Qwen/Gemma reasoning variants may emit reasoning inside `<think>…</think>` and
the final answer outside. The ChatML formatter in reasoning_model/ doesn't
parse these; we do it here so evals can score *answers*, not thinking traces.

If no `<think>` block is present, the whole text is treated as the answer.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)


@dataclass
class ThinkSplit:
    thinking: str       # concatenated text inside <think>…</think> blocks
    answer: str         # everything outside them, joined
    n_blocks: int


def split_think(text: str) -> ThinkSplit:
    blocks = _THINK_RE.findall(text)
    thinking = "\n".join(b.strip() for b in blocks)
    # Strip out every think block (including tags) to get the answer body.
    answer = _THINK_RE.sub("", text).strip()
    return ThinkSplit(thinking=thinking, answer=answer, n_blocks=len(blocks))


def thinking_token_count(text: str, count_tokens) -> int:
    """Best-effort: tokenize the thinking text with the provider's tokenizer.

    `count_tokens` is a callable `str -> int`; we pass the provider's own
    so character vs token counts are consistent with every other report.
    """
    split = split_think(text)
    if not split.thinking:
        return 0
    return count_tokens(split.thinking)
