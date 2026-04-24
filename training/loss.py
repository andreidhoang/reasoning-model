"""GRPO loss: PPO-clipped surrogate + k3 KL-to-reference, masked-averaged
over response tokens."""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class LossStats:
    pg_loss: float
    kl_loss: float
    total_loss: float
    ratio_mean: float
    ratio_clip_frac: float
    kl_mean: float


def grpo_loss(
    new_logp: torch.Tensor,        # (B, T-1)  policy under current θ
    old_logp: torch.Tensor,        # (B, T-1)  policy under θ_old (rollout-time)
    ref_logp: torch.Tensor,        # (B, T-1)  frozen reference π_ref
    advantages: torch.Tensor,      # (B,)      per-sequence scalar
    mask: torch.Tensor,            # (B, T-1)  float 0/1 — response tokens
    *,
    clip_eps: float = 0.2,
    kl_beta: float = 0.04,
) -> tuple[torch.Tensor, LossStats]:
    # Broadcast advantage over response tokens.
    A = advantages.unsqueeze(-1)  # (B, 1)

    # PPO-clipped surrogate.
    log_ratio = new_logp - old_logp
    ratio = log_ratio.exp()
    unclipped = ratio * A
    clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * A
    pg_tok = -torch.min(unclipped, clipped)  # (B, T-1)

    # k3 unbiased KL estimator: r - log(r) - 1, where r = π_ref / π_θ.
    log_kl_r = ref_logp - new_logp
    kl_r = log_kl_r.exp()
    kl_tok = kl_r - log_kl_r - 1.0  # ≥ 0 by construction

    # Masked per-token average across the batch.
    mask_sum = mask.sum().clamp(min=1.0)
    pg_loss = (pg_tok * mask).sum() / mask_sum
    kl_loss = (kl_tok * mask).sum() / mask_sum
    total = pg_loss + kl_beta * kl_loss

    with torch.no_grad():
        r_mean = (ratio * mask).sum() / mask_sum
        clipped_bool = (ratio < 1.0 - clip_eps) | (ratio > 1.0 + clip_eps)
        clip_frac = (clipped_bool.float() * mask).sum() / mask_sum
        kl_mean = (kl_tok * mask).sum() / mask_sum
        stats = LossStats(
            pg_loss=pg_loss.item(),
            kl_loss=kl_loss.item(),
            total_loss=total.item(),
            ratio_mean=r_mean.item(),
            ratio_clip_frac=clip_frac.item(),
            kl_mean=kl_mean.item(),
        )
    return total, stats
