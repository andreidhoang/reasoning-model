"""GRPO trainer: orchestrates rollout → reward → advantage → PPO update."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import torch
import torch.nn as nn

from reasoning_model.configs.grpo import GRPOConfig
from reasoning_model.engine.inference_engine import Qwen3_5InferenceEngine
from reasoning_model.engine.loader import load_pretrained
from reasoning_model.training.advantages import group_normalize
from reasoning_model.training.checkpoint import save_policy, save_trainer_state
from reasoning_model.training.logging_utils import Logger, MetricAcc
from reasoning_model.training.logprobs import compute_response_logprobs
from reasoning_model.training.loss import grpo_loss
from reasoning_model.training.rewards import compose_rewards
from reasoning_model.training.rollout import RolloutBatch, rollout


def _dtype_from_str(s: str) -> torch.dtype:
    return {"float32": torch.float32, "float16": torch.float16,
            "bfloat16": torch.bfloat16}[s]


def _build_optimizer(model: nn.Module, cfg: GRPOConfig) -> torch.optim.Optimizer:
    """AdamW with no weight decay on 1-D params (norms / biases)."""
    decay, no_decay = [], []
    for _, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.ndim < 2 else decay).append(p)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": cfg.wd},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=cfg.lr,
        betas=cfg.betas,
    )


def _build_scheduler(optimizer, cfg: GRPOConfig):
    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.1, end_factor=1.0, total_iters=max(1, cfg.warmup_steps)
    )
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, cfg.total_steps - cfg.warmup_steps)
    )
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup, cosine], milestones=[cfg.warmup_steps]
    )


class _MicroBatch:
    __slots__ = ("sequences", "attention_mask", "response_mask",
                 "old_logprobs", "ref_logprobs", "advantages")

    def __init__(self, sequences, attention_mask, response_mask,
                 old_logprobs, ref_logprobs, advantages):
        self.sequences = sequences
        self.attention_mask = attention_mask
        self.response_mask = response_mask
        self.old_logprobs = old_logprobs
        self.ref_logprobs = ref_logprobs
        self.advantages = advantages


def _microbatches(batch: RolloutBatch, ref_logp: torch.Tensor,
                  advantages: torch.Tensor, micro_bsz: int) -> Iterable[_MicroBatch]:
    B = batch.sequences.shape[0]
    for s in range(0, B, micro_bsz):
        e = min(B, s + micro_bsz)
        yield _MicroBatch(
            sequences=batch.sequences[s:e],
            attention_mask=batch.attention_mask[s:e],
            response_mask=batch.response_mask[s:e],
            old_logprobs=batch.old_logprobs[s:e],
            ref_logprobs=ref_logp[s:e],
            advantages=advantages[s:e],
        )


class GRPOTrainer:
    def __init__(
        self,
        cfg: GRPOConfig,
        policy_engine: Qwen3_5InferenceEngine,
        ref_model: nn.Module,
        logger: Logger | None = None,
    ):
        self.cfg = cfg
        self.engine = policy_engine
        self.policy = policy_engine.model
        self.ref = ref_model
        self.tokenizer = policy_engine.tokenizer
        self.device = policy_engine.device
        self.dtype = _dtype_from_str(cfg.dtype)
        self.logger = logger or Logger()

        for p in self.ref.parameters():
            p.requires_grad_(False)
        self.ref.eval()

        self.optimizer = _build_optimizer(self.policy, cfg)
        self.scheduler = _build_scheduler(self.optimizer, cfg)
        self.step = 0

        text_cfg = (policy_engine.config.get_text_config()
                    if hasattr(policy_engine.config, "get_text_config")
                    else policy_engine.config)
        self.tie_word_embeddings = bool(getattr(text_cfg, "tie_word_embeddings", False))

    # ---------------------------------------------------------------------
    # Public API
    # ---------------------------------------------------------------------

    @classmethod
    def from_checkpoint(cls, cfg: GRPOConfig, logger: Logger | None = None) -> "GRPOTrainer":
        """Build trainer by loading the policy + an identical frozen reference."""
        dtype = _dtype_from_str(cfg.dtype)
        engine = Qwen3_5InferenceEngine.from_pretrained(
            cfg.checkpoint_dir, device=cfg.device, dtype=dtype
        )
        ref_model = load_pretrained(
            cfg.checkpoint_dir, dtype=dtype, device=cfg.device, strict=False
        )
        return cls(cfg, engine, ref_model, logger=logger)

    def train_step(self, prompts: list[str], golds: list[str]) -> dict:
        cfg = self.cfg

        # 1. Rollout under π_θ_old.
        self.policy.eval()
        with torch.no_grad():
            batch = rollout(
                self.engine,
                prompts,
                G=cfg.group_size,
                max_new_tokens=cfg.max_new_tokens,
                temperature=cfg.rollout_temperature,
                top_p=cfg.rollout_top_p,
                top_k=cfg.rollout_top_k,
            )

        # 2. Reward + group-normalized advantage.
        golds_expanded = [golds[int(g)] for g in batch.group_ids]
        per_row = [
            compose_rewards(c, gold, w_format=cfg.w_format, w_acc=cfg.w_acc)
            for c, gold in zip(batch.completions_text, golds_expanded)
        ]
        totals = torch.tensor([r["total"] for r in per_row],
                              device=self.device, dtype=torch.float32)
        accs = torch.tensor([r["accuracy"] for r in per_row], device=self.device)
        fmts = torch.tensor([r["format"] for r in per_row], device=self.device)
        advantages = group_normalize(totals, batch.group_ids)

        # 3. Reference log-probs (frozen, no grad, autocast bf16).
        # Microbatched: the (B, T, V) fp32 logits upcast inside the helper is
        # huge (~15 GB for B=32, T=~800, V=152k). Microbatching keeps peak
        # VRAM bounded; results are identical since the ref is frozen.
        B_total = batch.sequences.shape[0]
        ref_logp_chunks = []
        with torch.no_grad():
            for s in range(0, B_total, cfg.micro_bsz):
                e = min(B_total, s + cfg.micro_bsz)
                chunk_logp, _, _ = compute_response_logprobs(
                    self.ref,
                    batch.sequences[s:e],
                    batch.attention_mask[s:e],
                    batch.response_mask[s:e],
                    dtype=self.dtype,
                    use_autocast=cfg.use_autocast,
                    return_entropy=False,   # ref entropy never logged
                )
                ref_logp_chunks.append(chunk_logp)
        ref_logp = torch.cat(ref_logp_chunks, dim=0)

        # 4. Inner PPO epochs.
        self.policy.train()
        acc = MetricAcc()
        grad_norm_val = 0.0
        accum_counter = 0
        self.optimizer.zero_grad(set_to_none=True)

        for _ in range(cfg.inner_epochs):
            for mb in _microbatches(batch, ref_logp, advantages, cfg.micro_bsz):
                new_logp, entropy, resp_mask_shift = compute_response_logprobs(
                    self.policy,
                    mb.sequences,
                    mb.attention_mask,
                    mb.response_mask,
                    dtype=self.dtype,
                    use_autocast=cfg.use_autocast,
                )
                loss, stats = grpo_loss(
                    new_logp=new_logp,
                    old_logp=mb.old_logprobs,
                    ref_logp=mb.ref_logprobs,
                    advantages=mb.advantages,
                    mask=resp_mask_shift,
                    clip_eps=cfg.clip_eps,
                    kl_beta=cfg.kl_beta,
                )
                (loss / cfg.grad_accum_steps).backward()
                accum_counter += 1

                if accum_counter % cfg.grad_accum_steps == 0:
                    grad_norm_val = torch.nn.utils.clip_grad_norm_(
                        self.policy.parameters(), cfg.max_grad_norm
                    ).item()
                    self.optimizer.step()
                    self.optimizer.zero_grad(set_to_none=True)

                with torch.no_grad():
                    ent_mean = ((entropy * resp_mask_shift).sum()
                                / resp_mask_shift.sum().clamp(min=1.0)).item()
                acc.add(
                    pg_loss=stats.pg_loss,
                    kl_loss=stats.kl_loss,
                    total_loss=stats.total_loss,
                    ratio_mean=stats.ratio_mean,
                    ratio_clip_frac=stats.ratio_clip_frac,
                    kl_mean=stats.kl_mean,
                    entropy=ent_mean,
                    grad_norm=grad_norm_val,
                )

        self.scheduler.step()
        self.step += 1

        # 5. Outer-step metrics.
        with torch.no_grad():
            resp_lens = batch.response_mask.sum(dim=-1).float()
            eos_frac = ((batch.response_mask.sum(dim=-1) > 0)
                        & ((batch.response_mask.sum(dim=-1) < cfg.max_new_tokens))).float().mean().item()

        metrics = acc.mean()
        metrics.update({
            "reward/mean": totals.mean().item(),
            "reward/std": totals.std(unbiased=False).item(),
            "reward/acc_frac": accs.mean().item(),
            "reward/format_frac": fmts.mean().item(),
            "adv/mean": advantages.mean().item(),
            "adv/std": advantages.std(unbiased=False).item(),
            "resp_len/mean": resp_lens.mean().item(),
            "resp_len/p95": torch.quantile(resp_lens, 0.95).item(),
            "eos_frac": eos_frac,
            "lr": self.optimizer.param_groups[0]["lr"],
        })
        if self.step % cfg.log_every == 0:
            self.logger.log(metrics, step=self.step)
        return metrics

    def save(self, tag: str | None = None) -> Path:
        tag = tag if tag is not None else f"step-{self.step}"
        dst = Path(self.cfg.out_dir) / tag
        save_policy(
            self.policy,
            self.cfg.checkpoint_dir,
            dst,
            tie_word_embeddings=self.tie_word_embeddings,
        )
        save_trainer_state(
            dst / "trainer_state.pt",
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            step=self.step,
            cfg_dict=self.cfg.to_dict(),
        )
        return dst
