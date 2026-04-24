"""Unit tests for the GRPO training pipeline.

These run on CPU against a tiny random-weights Qwen3.5 config, no checkpoint
needed. Focus: numerical correctness of the math (rewards, advantages, loss)
and the two alignment-critical tensor ops (logprobs with left padding, and
step→shift scatter).
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import math

import pytest
import torch

from reasoning_model.configs.qwen3_5 import Qwen3_5TextConfig
from reasoning_model.models.qwen3_5 import Qwen3_5ForCausalLM
from reasoning_model.training.advantages import group_normalize
from reasoning_model.training.logprobs import compute_response_logprobs
from reasoning_model.training.loss import grpo_loss
from reasoning_model.training.rewards import (
    accuracy_reward,
    compose_rewards,
    format_reward,
)
from reasoning_model.training.rollout import _scatter_step_to_shift


def _tiny_model() -> Qwen3_5ForCausalLM:
    cfg = Qwen3_5TextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        rope_parameters={"rope_theta": 10000.0, "rope_type": "default"},
        layer_types=["full_attention", "full_attention"],
        linear_num_key_heads=2, linear_num_value_heads=2,
        linear_key_head_dim=8, linear_value_head_dim=8, linear_conv_kernel_dim=4,
        eos_token_id=5, pad_token_id=0, tie_word_embeddings=True,
    )
    torch.manual_seed(0)
    return Qwen3_5ForCausalLM(cfg).eval()


# ---------------------------------------------------------------------------
# Rewards
# ---------------------------------------------------------------------------

def test_format_reward_cases():
    assert format_reward("I think 7*8=56") == 0.0
    assert format_reward("<think>x</think>") == 0.5
    assert format_reward("\\boxed{56}") == 0.5
    assert format_reward("<think>x</think> \\boxed{56}") == 1.0


def test_accuracy_reward_cases():
    assert accuracy_reward("\\boxed{56}", "56") == 1.0
    assert accuracy_reward("\\boxed{56.0}", "56") == 1.0
    assert accuracy_reward("\\boxed{1,234}", "1234") == 1.0
    assert accuracy_reward("no box here", "56") == 0.0
    assert accuracy_reward("\\boxed{fifty-six}", "56") == 0.0
    assert accuracy_reward("\\boxed{42}", "56") == 0.0


def test_compose_rewards():
    r = compose_rewards("<think>x</think>\\boxed{56}", "56")
    assert r["format"] == 1.0
    assert r["accuracy"] == 1.0
    assert math.isclose(r["total"], 0.2 * 1.0 + 1.0 * 1.0)


# ---------------------------------------------------------------------------
# Advantages
# ---------------------------------------------------------------------------

def test_group_normalize():
    rewards = torch.tensor([1.0, 0.0, 0.0, 1.0, 0.2, 0.2, 0.2, 0.2])
    groups = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
    adv = group_normalize(rewards, groups)

    # Group 0 should have mean ~0 and std ~1 (population std).
    g0 = adv[:4]
    assert torch.allclose(g0.mean(), torch.tensor(0.0), atol=1e-5)
    assert torch.allclose(g0.std(unbiased=False), torch.tensor(1.0), atol=1e-4)

    # Group 1 is zero-variance → all advantages zero.
    g1 = adv[4:]
    assert torch.allclose(g1, torch.zeros_like(g1), atol=1e-5)


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------

def test_grpo_loss_zero_at_ref_and_zero_advantage():
    B, T = 2, 5
    # ratio=1 because new==old; kl=0 because new==ref; adv=0.
    lp = torch.randn(B, T)
    adv = torch.zeros(B)
    mask = torch.ones(B, T)
    loss, stats = grpo_loss(
        new_logp=lp, old_logp=lp.clone(), ref_logp=lp.clone(),
        advantages=adv, mask=mask,
    )
    assert abs(stats.pg_loss) < 1e-6
    assert abs(stats.kl_loss) < 1e-6
    assert abs(stats.total_loss) < 1e-6
    assert abs(stats.ratio_mean - 1.0) < 1e-6
    assert stats.ratio_clip_frac == 0.0


def test_grpo_loss_sign_on_positive_advantage():
    """When advantage > 0 and new_logp > old_logp, loss should be negative."""
    B, T = 1, 4
    new_lp = torch.tensor([[0.0, 0.0, 0.0, 0.0]])
    old_lp = torch.tensor([[-0.1, -0.1, -0.1, -0.1]])  # ratio > 1
    ref_lp = new_lp.clone()
    adv = torch.tensor([1.0])
    mask = torch.ones(B, T)
    loss, stats = grpo_loss(new_logp=new_lp, old_logp=old_lp,
                            ref_logp=ref_lp, advantages=adv, mask=mask)
    assert loss.item() < 0.0, "positive-advantage pg_loss must be negative"


def test_grpo_loss_clip_fraction_nonzero_when_ratio_outside_band():
    B, T = 1, 4
    new_lp = torch.tensor([[0.0, 0.0, 0.0, 0.0]])
    old_lp = torch.tensor([[-1.0, -1.0, -1.0, -1.0]])  # ratio = e ≈ 2.72, outside [0.8, 1.2]
    ref_lp = new_lp.clone()
    adv = torch.tensor([1.0])
    mask = torch.ones(B, T)
    _, stats = grpo_loss(new_logp=new_lp, old_logp=old_lp, ref_logp=ref_lp,
                         advantages=adv, mask=mask, clip_eps=0.2)
    assert stats.ratio_clip_frac == 1.0


# ---------------------------------------------------------------------------
# Logprobs: left-pad invariance + grad
# ---------------------------------------------------------------------------

def test_compute_response_logprobs_shape_and_grad():
    model = _tiny_model()
    B, T = 2, 6
    ids = torch.randint(1, 50, (B, T))   # avoid 0 (pad)
    attn = torch.ones(B, T, dtype=torch.long)
    resp = torch.ones(B, T, dtype=torch.bool)
    lp, ent, m = compute_response_logprobs(model, ids, attn, resp, use_autocast=False)
    assert lp.shape == (B, T - 1)
    assert ent.shape == (B, T - 1)
    assert m.shape == (B, T - 1)
    assert lp.requires_grad


def test_compute_response_logprobs_left_pad_invariance():
    """Padding on the left with a correct attention_mask must not change logits
    for the real tokens."""
    model = _tiny_model()
    # Row A: unpadded
    ids_A = torch.tensor([[10, 11, 12, 13, 14]])
    attn_A = torch.ones_like(ids_A)
    resp_A = torch.ones_like(ids_A, dtype=torch.bool)
    # Row B: 2 pads on the left
    ids_B = torch.tensor([[0, 0, 10, 11, 12, 13, 14]])
    attn_B = torch.tensor([[0, 0, 1, 1, 1, 1, 1]])
    resp_B = torch.ones_like(ids_B, dtype=torch.bool)

    with torch.no_grad():
        lp_A, _, _ = compute_response_logprobs(model, ids_A, attn_A, resp_A,
                                               use_autocast=False)
        lp_B, _, _ = compute_response_logprobs(model, ids_B, attn_B, resp_B,
                                               use_autocast=False)

    # lp_A shape (1, 4), lp_B shape (1, 6). The last 4 of lp_B must match lp_A
    # because the real tokens sit at the same logical positions.
    torch.testing.assert_close(lp_B[:, -4:], lp_A, atol=1e-4, rtol=1e-3)


# ---------------------------------------------------------------------------
# Rollout scatter alignment
# ---------------------------------------------------------------------------

def test_scatter_step_to_shift_alignment():
    # prompt_len=3, max_new_tokens=5, T_full=8 → shift length = 7.
    # step index j in step_logprobs maps to shift index prompt_len-1+j = 2+j.
    step = torch.tensor([[10.0, 11.0, 12.0, 13.0, 14.0]])
    prompt_lens = torch.tensor([3])
    out = _scatter_step_to_shift(step, prompt_lens, T_full=8)
    assert out.shape == (1, 7)
    expected = torch.tensor([[0.0, 0.0, 10.0, 11.0, 12.0, 13.0, 14.0]])
    torch.testing.assert_close(out, expected)


def test_scatter_step_to_shift_varying_prompt_lens():
    step = torch.tensor([[1.0, 2.0, 3.0],
                         [4.0, 5.0, 6.0]])
    prompt_lens = torch.tensor([2, 4])
    out = _scatter_step_to_shift(step, prompt_lens, T_full=7)  # shift length 6
    expected = torch.tensor([
        [0.0, 1.0, 2.0, 3.0, 0.0, 0.0],   # pl=2 → start=1
        [0.0, 0.0, 0.0, 4.0, 5.0, 6.0],   # pl=4 → start=3
    ])
    torch.testing.assert_close(out, expected)
