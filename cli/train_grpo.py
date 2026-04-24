"""GRPO RL training CLI for Qwen3.5 0.8B (DeepSeek-R1 style).

Examples:
    # Quick smoke test on hardcoded toy problems:
    python -m reasoning_model.cli.train_grpo \\
        --checkpoint /path/to/Qwen3.5-0.8B \\
        --dataset toy --total-steps 4 --group-size 4 --prompt-batch 2 \\
        --max-new-tokens 32

    # Real run on GSM8K:
    python -m reasoning_model.cli.train_grpo \\
        --checkpoint /path/to/Qwen3.5-0.8B \\
        --dataset gsm8k --total-steps 500 --group-size 8 --prompt-batch 4 \\
        --out-dir ./runs/grpo-0p8b --wandb-project my-grpo
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch

from reasoning_model.configs.grpo import GRPOConfig
from reasoning_model.training.dataset import (
    download_and_cache_gsm8k,
    iter_batches,
    load_jsonl,
    toy_dataset,
)
from reasoning_model.training.logging_utils import Logger
from reasoning_model.training.trainer import GRPOTrainer


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="GRPO RL training for Qwen3.5")
    p.add_argument("--checkpoint", type=str, required=True,
                   help="Path to HF-format Qwen3.5 checkpoint directory")
    p.add_argument("--dataset", type=str, default="gsm8k", choices=["gsm8k", "toy"])
    p.add_argument("--dataset-cache-dir", type=str, default="./.cache/gsm8k")
    p.add_argument("--out-dir", type=str, default="./runs/grpo")
    # algorithm
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--kl-beta", type=float, default=0.04)
    p.add_argument("--inner-epochs", type=int, default=4)
    p.add_argument("--rollout-temperature", type=float, default=1.0)
    p.add_argument("--rollout-top-p", type=float, default=1.0)
    p.add_argument("--max-new-tokens", type=int, default=512)
    # optim
    p.add_argument("--lr", type=float, default=1e-6)
    p.add_argument("--wd", type=float, default=0.01)
    p.add_argument("--warmup-steps", type=int, default=20)
    p.add_argument("--total-steps", type=int, default=1000)
    p.add_argument("--prompt-batch", type=int, default=4)
    p.add_argument("--micro-bsz", type=int, default=4)
    p.add_argument("--grad-accum-steps", type=int, default=1)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    # misc
    p.add_argument("--dtype", type=str, default="bfloat16",
                   choices=["float32", "float16", "bfloat16"])
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-every", type=int, default=1)
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--wandb-project", type=str, default=None)
    p.add_argument("--run-name", type=str, default=None)
    return p.parse_args()


def _load_records(dataset: str, cache_dir: str) -> list[dict]:
    if dataset == "toy":
        return toy_dataset()
    if dataset == "gsm8k":
        path = download_and_cache_gsm8k(cache_dir)
        return load_jsonl(path)
    raise ValueError(f"unknown dataset: {dataset!r}")


def main() -> None:
    args = _parse_args()
    cfg = GRPOConfig(
        checkpoint_dir=args.checkpoint,
        dataset=args.dataset,
        dataset_cache_dir=args.dataset_cache_dir,
        out_dir=args.out_dir,
        group_size=args.group_size,
        clip_eps=args.clip_eps,
        kl_beta=args.kl_beta,
        inner_epochs=args.inner_epochs,
        rollout_temperature=args.rollout_temperature,
        rollout_top_p=args.rollout_top_p,
        max_new_tokens=args.max_new_tokens,
        lr=args.lr,
        wd=args.wd,
        warmup_steps=args.warmup_steps,
        total_steps=args.total_steps,
        prompt_batch=args.prompt_batch,
        micro_bsz=args.micro_bsz,
        grad_accum_steps=args.grad_accum_steps,
        max_grad_norm=args.max_grad_norm,
        dtype=args.dtype,
        device=args.device,
        seed=args.seed,
        log_every=args.log_every,
        save_every=args.save_every,
        wandb_project=args.wandb_project,
        run_name=args.run_name,
    )

    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    Path(cfg.out_dir).mkdir(parents=True, exist_ok=True)
    logger = Logger(project=cfg.wandb_project, run_name=cfg.run_name, cfg=cfg.to_dict())

    print(f"[train_grpo] loading policy + ref from {cfg.checkpoint_dir}")
    trainer = GRPOTrainer.from_checkpoint(cfg, logger=logger)
    print(f"[train_grpo] trainer ready: {trainer.engine}")

    records = _load_records(cfg.dataset, cfg.dataset_cache_dir)
    print(f"[train_grpo] dataset={cfg.dataset} records={len(records)}")

    stream = iter_batches(records, cfg.prompt_batch, shuffle=True, seed=cfg.seed)
    for step in range(1, cfg.total_steps + 1):
        prompts, golds = next(stream)
        trainer.train_step(prompts, golds)
        if step % cfg.save_every == 0 or step == cfg.total_steps:
            dst = trainer.save()
            print(f"[train_grpo] saved checkpoint to {dst}")

    logger.finish()


if __name__ == "__main__":
    main()
