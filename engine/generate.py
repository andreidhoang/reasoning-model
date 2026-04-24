"""
Model-agnostic autoregressive generation primitives.

Provides:
    generate(model, input_ids, ...)        — low-level decode loop with KV cache
    chat(model, tokenizer, messages, ...)  — high-level: ChatML format + generate + decode

Works with any model that:
    - exposes a HF-style forward(input_ids=..., past_key_values=..., use_cache=True)
    - returns an object with `.logits` and `.past_key_values`

Used by Qwen3.5; should work for Gemma4 (or any HF-compatible LM in this repo).

Why not use HF `GenerationMixin`? We deliberately stripped it to keep the model
self-contained. This module is the lightweight replacement.
"""

from __future__ import annotations

from typing import Callable, Optional

import torch
import torch.nn.functional as F

from reasoning_model.engine.chatml import format_chatml


# =====================================================================================
# Shared helpers (also used by class-based engines: gemma4.py, qwen3_5.py)
# =====================================================================================

def left_pad_sequences(sequences: list[torch.Tensor], padding_value: int = 0) -> torch.Tensor:
    """Left-pad 1D LongTensors to equal length, stack into `(B, max_len)`.

    Used for batched prefill so all prompts end at the same column.
    """
    max_len = max(s.size(0) for s in sequences)
    out = []
    for s in sequences:
        pad = max_len - s.size(0)
        if pad > 0:
            s = torch.cat([torch.full((pad,), padding_value, dtype=s.dtype, device=s.device), s])
        out.append(s)
    return torch.stack(out, dim=0)


# Backwards-compat alias for the previous private name (used by gemma4.py / qwen3_5.py).
_left_pad_sequences = left_pad_sequences


# =====================================================================================
# Token sampling
# =====================================================================================

def _sample_next(
    logits: torch.Tensor,
    do_sample: bool,
    temperature: float,
    top_k: int,
    top_p: float,
) -> torch.Tensor:
    """Pick next token IDs from `logits` of shape `(batch, vocab)`. Returns `(batch, 1)`."""
    if not do_sample:
        return logits.argmax(dim=-1, keepdim=True)

    if temperature != 1.0:
        logits = logits / temperature

    if top_k > 0:
        topk_vals, _ = logits.topk(min(top_k, logits.size(-1)), dim=-1)
        logits = torch.where(
            logits < topk_vals[..., -1:],
            torch.full_like(logits, float("-inf")),
            logits,
        )

    if top_p < 1.0:
        sorted_logits, sorted_idx = logits.sort(descending=True, dim=-1)
        cumprobs = sorted_logits.softmax(dim=-1).cumsum(dim=-1)
        sorted_mask = cumprobs > top_p
        sorted_mask[..., 1:] = sorted_mask[..., :-1].clone()
        sorted_mask[..., 0] = False
        idx_to_remove = sorted_mask.scatter(1, sorted_idx, sorted_mask)
        logits = logits.masked_fill(idx_to_remove, float("-inf"))

    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)


# =====================================================================================
# Generate loop
# =====================================================================================

@torch.no_grad()
def generate(
    model,
    input_ids: torch.Tensor,
    *,
    max_new_tokens: int = 256,
    do_sample: bool = False,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    eos_token_id: Optional[int | list[int]] = None,
    on_token: Optional[Callable[[int], None]] = None,
    return_logprobs: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Autoregressively generate up to `max_new_tokens` after `input_ids`.

    Args:
        model: any LM whose forward returns `(logits, past_key_values)`-shaped output.
        input_ids: prompt token IDs of shape `(batch, prompt_len)`.
        max_new_tokens: hard cap on tokens generated.
        do_sample: greedy (False) vs sampling (True).
        temperature, top_k, top_p: sampling controls (ignored when do_sample=False).
        eos_token_id: int or list[int] — generation stops on first match (batch=1 only).
        on_token: optional callback fired with each new token id (for streaming).
        return_logprobs: if True, also return per-token log-probabilities of the
            sampled tokens under the **raw** (unscaled, unfiltered) softmax. This
            reflects the base model's confidence and is what Best-of-N scorers
            and SC tie-breakers want — independent of temperature/top-k/top-p.

    Returns:
        If `return_logprobs=False`: full sequence tensor `(batch, prompt_len + n_generated)`.
        If `return_logprobs=True`: tuple `(all_ids, logprobs)` where `logprobs` has
            shape `(batch, n_generated)`. For batch=1 with EOS, trailing columns
            beyond the EOS are not emitted (same truncation as `all_ids`).
    """
    if input_ids.dim() != 2:
        raise ValueError(f"input_ids must be 2D (batch, seq), got {tuple(input_ids.shape)}")

    eos_set: set[int] = set()
    if isinstance(eos_token_id, int):
        eos_set = {eos_token_id}
    elif eos_token_id:
        eos_set = set(eos_token_id)

    # Prefill: forward the entire prompt, take last-position logits, save cache.
    out = model(input_ids=input_ids, use_cache=True)
    cache = out.past_key_values
    next_logits = out.logits[:, -1, :]

    all_ids = input_ids
    bsz = input_ids.size(0)
    token_logps: list[torch.Tensor] = []  # each entry: (batch, 1)

    for _ in range(max_new_tokens):
        next_token = _sample_next(next_logits, do_sample, temperature, top_k, top_p)
        all_ids = torch.cat([all_ids, next_token], dim=-1)

        if return_logprobs:
            # Use raw logits (pre-temperature, pre-filter) so the logprob reflects
            # the base model's confidence, not the sampling-policy's warped view.
            logp = F.log_softmax(next_logits, dim=-1).gather(-1, next_token)
            token_logps.append(logp)

        if on_token is not None and bsz == 1:
            on_token(int(next_token.item()))

        if bsz == 1 and eos_set and int(next_token.item()) in eos_set:
            break

        out = model(input_ids=next_token, past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        next_logits = out.logits[:, -1, :]

    if return_logprobs:
        logprobs = torch.cat(token_logps, dim=-1) if token_logps else \
            torch.empty((bsz, 0), dtype=next_logits.dtype, device=next_logits.device)
        return all_ids, logprobs
    return all_ids


# =====================================================================================
# Chat helper (ChatML format)
# =====================================================================================

@torch.no_grad()
def chat(
    model,
    tokenizer,
    messages: list[dict],
    *,
    max_new_tokens: int = 256,
    do_sample: bool = True,
    temperature: float = 0.7,
    top_p: float = 0.9,
    top_k: int = 0,
    eos_token_id: Optional[int | list[int]] = None,
    stream: bool = False,
) -> str:
    """High-level: format messages → tokenize → generate → decode just the new text."""
    prompt = format_chatml(messages, add_generation_prompt=True)

    # Tokenizer can be HF fast `tokenizers.Tokenizer` (returns Encoding with .ids)
    # OR `transformers.PreTrainedTokenizer` (.encode returns list[int] directly).
    encoded = tokenizer.encode(prompt)
    prompt_ids = encoded.ids if hasattr(encoded, "ids") else encoded

    device = next(model.parameters()).device
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    # Auto-discover Qwen ChatML EOS if caller didn't pass one.
    if eos_token_id is None and hasattr(tokenizer, "token_to_id"):
        im_end = tokenizer.token_to_id("<|im_end|>")
        if im_end is not None:
            eos_token_id = im_end

    on_token = None
    if stream:
        def on_token(tid: int):
            print(tokenizer.decode([tid]), end="", flush=True)

    out_ids = generate(
        model, input_ids,
        max_new_tokens=max_new_tokens,
        do_sample=do_sample, temperature=temperature, top_k=top_k, top_p=top_p,
        eos_token_id=eos_token_id, on_token=on_token,
    )

    new_ids = out_ids[0, input_ids.size(1):].tolist()
    if stream:
        print()
    return tokenizer.decode(new_ids)
