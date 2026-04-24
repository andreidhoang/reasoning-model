"""
ChatML formatting helper.

Qwen models (including Qwen3.5) use the ChatML conversation template:
    <|im_start|>{role}
    {content}<|im_end|>

with `<|im_start|>assistant\\n` appended as the generation prompt.

This module is intentionally minimal — for full chat-template parity (custom
templates, tool calls), use the checkpoint's own `chat_template.jinja` via
`transformers.AutoTokenizer.apply_chat_template`.
"""

from __future__ import annotations


def format_chatml(messages: list[dict], add_generation_prompt: bool = True) -> str:
    """Format a list of `{"role", "content"}` dicts into a ChatML prompt string."""
    parts = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>" for m in messages]
    text = "\n".join(parts)
    if add_generation_prompt:
        text += "\n<|im_start|>assistant\n"
    return text


# Backwards-compat alias for code that imported the previous private name.
_format_chatml = format_chatml
