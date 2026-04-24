"""Batch-sample G completions per prompt and package tensors for GRPO.

We leverage the existing inference engine's batched generate() which already
handles KV-caching, left-padding, sampling, and per-step log-prob capture.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class RolloutBatch:
    sequences: torch.Tensor        # (N*G, T_full) int64 — prompt + response, padded
    attention_mask: torch.Tensor   # (N*G, T_full) int
    response_mask: torch.Tensor    # (N*G, T_full) bool — 1 on response tokens up to & incl first EOS
    old_logprobs: torch.Tensor     # (N*G, T_full-1) float — aligned to shift-label positions
    prompt_lens: torch.Tensor      # (N*G,) int
    completions_text: list[str]    # decoded response texts, for reward scoring
    group_ids: torch.Tensor        # (N*G,) int — which prompt this row belongs to


@torch.no_grad()
def rollout(
    engine,
    prompts: list[str],
    *,
    G: int,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_p: float = 1.0,
    top_k: int = 0,
) -> RolloutBatch:
    """Sample G completions per prompt; return tensors ready for GRPO."""
    # (1) Expand prompts so each appears G times, contiguous.
    expanded = [p for p in prompts for _ in range(G)]
    group_ids = torch.arange(len(prompts), device=engine.device).repeat_interleave(G)

    # (2) One batched generate call. Engine returns a dict.
    out = engine.generate(
        expanded,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        return_logprobs=True,
    )
    sequences = out["sequences"]            # (N*G, T_full)
    attention_mask = out["attention_mask"]  # (N*G, T_full)
    step_logprobs = out["logprobs"]         # (N*G, max_new_tokens)

    # (3) Recover per-row prompt length. The engine left-pads prompts; responses
    #     are appended to the right. T_full = T_prompt_max + max_new_tokens, and
    #     the prompt region is the first T_prompt_max columns.
    T_full = sequences.shape[1]
    T_prompt_max = T_full - max_new_tokens
    prompt_lens = attention_mask[:, :T_prompt_max].sum(dim=1).to(torch.long)  # (N*G,)

    # (4) Build response_mask: 1 on response tokens up to & including first EOS.
    response_mask = _build_response_mask(
        sequences, prompt_lens, engine.eos_token_ids, max_new_tokens
    )

    # (5) Scatter step_logprobs into shift-label coordinate system.
    old_logprobs = _scatter_step_to_shift(step_logprobs, prompt_lens, T_full)

    # (6) Decode each response (truncated at first EOS inclusive).
    completions_text = _decode_responses(
        engine.tokenizer, sequences, prompt_lens, max_new_tokens, engine.eos_token_ids
    )

    return RolloutBatch(
        sequences=sequences,
        attention_mask=attention_mask,
        response_mask=response_mask,
        old_logprobs=old_logprobs,
        prompt_lens=prompt_lens,
        completions_text=completions_text,
        group_ids=group_ids,
    )


def _build_response_mask(
    sequences: torch.Tensor,
    prompt_lens: torch.Tensor,
    eos_ids: set[int],
    max_new_tokens: int,
) -> torch.Tensor:
    """1 on response slots up to & including first EOS. 0 on prompt + post-EOS pads."""
    B, T = sequences.shape
    mask = torch.zeros(B, T, dtype=torch.bool, device=sequences.device)
    for i in range(B):
        pl = int(prompt_lens[i])
        end = min(pl + max_new_tokens, T)
        mask[i, pl:end] = True
        for j in range(pl, end):
            if int(sequences[i, j]) in eos_ids:
                mask[i, j + 1:end] = False
                break
    return mask


def _scatter_step_to_shift(
    step_logprobs: torch.Tensor,
    prompt_lens: torch.Tensor,
    T_full: int,
) -> torch.Tensor:
    """Place rollout-step log-probs into (B, T_full-1) shift-label coordinates.

    Response token j (0-indexed within the response) sits at full_ids[:, prompt_len+j].
    It is predicted from position prompt_len+j-1, so its shift-label index is
    prompt_len+j-1. We scatter step_logprobs[:, j] into that column.
    """
    B, R = step_logprobs.shape
    out = torch.zeros(B, T_full - 1, dtype=step_logprobs.dtype, device=step_logprobs.device)
    for i in range(B):
        pl = int(prompt_lens[i])
        start = pl - 1
        end = min(start + R, T_full - 1)
        length = end - start
        if length > 0:
            out[i, start:end] = step_logprobs[i, :length]
    return out


def _decode_responses(
    tokenizer,
    sequences: torch.Tensor,
    prompt_lens: torch.Tensor,
    max_new_tokens: int,
    eos_ids: set[int],
) -> list[str]:
    """Decode the response region of each row, truncating at the first EOS (inclusive)."""
    texts: list[str] = []
    for i in range(sequences.shape[0]):
        pl = int(prompt_lens[i])
        end = min(pl + max_new_tokens, sequences.shape[1])
        resp_ids = sequences[i, pl:end].tolist()
        for k, tid in enumerate(resp_ids):
            if tid in eos_ids:
                resp_ids = resp_ids[: k + 1]
                break
        texts.append(tokenizer.decode(resp_ids))
    return texts
