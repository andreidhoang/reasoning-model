# /workspace/reasoning_model/training/logprobs.py
"""Grad-enabled per-token log-probabilities for GRPO training.

The inference engine's `.forward_pass` is wrapped in @torch.no_grad(), so it
cannot be used for the training forward. This module provides a twin that
keeps gradients, handles left-padded batches correctly, and returns only the
tokens we want to train on.
"""
from __future__ import annotations
import contextlib
import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_response_logprobs(
    model: nn.Module,
    full_ids: torch.LongTensor,        # (B, T)
    attention_mask: torch.Tensor,      # (B, T)  1 = real, 0 = pad
    response_mask: torch.Tensor,       # (B, T)  1 = response token to train on
    *,
    dtype: torch.dtype = torch.bfloat16,
    use_autocast: bool = True,
    return_entropy: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Teacher-forced forward; returns (token_logp, entropy, resp_mask_shift).

    All three outputs are shape (B, T-1), aligned to *predicting* positions
    1..T-1 of full_ids from positions 0..T-2.

    VRAM note: the fp32 log-softmax tensor has shape (B, T-1, V) and is the
    largest transient allocation here. For Qwen3.5 V=151936, that's ~4 bytes
    × B × T × 152k. We do NOT materialize `probs = exp(logp_all)` as a
    separate tensor — entropy uses logsumexp + a fused reduction to keep
    peak memory close to a single (B, T-1, V) tensor instead of two.
    """
    position_ids = (attention_mask.cumsum(dim=1) - 1).clamp(min=0)  # (B, T)

    cm = (torch.amp.autocast("cuda", dtype=dtype)) if use_autocast else contextlib.nullcontext()
    with cm:
        out = model(
            input_ids=full_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=False,
        )

    # Compute log-softmax directly over the shifted slice (avoids holding the
    # full fp32 logits and its view alive at the same time). This keeps peak
    # fp32 vocab-sized memory to roughly ONE (B, T-1, V) tensor instead of two.
    shift_logits = out.logits[:, :-1, :].float()                              # (B, T-1, V) fp32
    del out
    shift_labels = full_ids[:, 1:]                                            # (B, T-1)

    logp_all = F.log_softmax(shift_logits, dim=-1)                            # (B, T-1, V) fp32
    del shift_logits
    token_logp = logp_all.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)  # (B, T-1)

    if return_entropy:
        with torch.no_grad():
            entropy = -(logp_all.exp() * logp_all).sum(dim=-1)                # (B, T-1)
    else:
        entropy = torch.zeros_like(token_logp)
    del logp_all

    resp_mask_shift = response_mask[:, 1:].to(token_logp.dtype)  # (B, T-1)
    return token_logp, entropy, resp_mask_shift
