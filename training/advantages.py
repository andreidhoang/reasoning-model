"""Group-normalized advantage: the heart of GRPO.

For each group (all rollouts sharing the same prompt), subtract the group
mean and divide by group std. The result is a per-sequence scalar advantage
that we broadcast across response tokens in the loss.

Intuition: sampling G completions from the same prompt makes the empirical
mean of their rewards a zero-variance baseline, and the empirical std rescales
the signal so easy and hard prompts contribute comparably. No value network.
"""
from __future__ import annotations

import torch


def group_normalize(
    rewards: torch.Tensor,     # (B,) float
    group_ids: torch.Tensor,   # (B,) int
    *,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Return advantages (B,) with per-group mean 0 and std ~1."""
    assert rewards.shape == group_ids.shape and rewards.dim() == 1
    adv = torch.empty_like(rewards)
    for g in torch.unique(group_ids):
        mask = group_ids == g
        r = rewards[mask]
        mean = r.mean()
        std = r.std(unbiased=False)  # population std — we're normalizing a finite sample
        adv[mask] = (r - mean) / (std + eps)
    return adv
