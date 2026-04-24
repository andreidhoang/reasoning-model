"""Configuration for GRPO RL training on Qwen3.5 0.8B."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict


@dataclass
class GRPOConfig:
    # Model / data
    checkpoint_dir: str = ""
    dataset: str = "gsm8k"             # "gsm8k" | "toy"
    dataset_cache_dir: str = "./.cache/gsm8k"
    out_dir: str = "./runs/grpo"

    # GRPO algorithm
    group_size: int = 8                # G rollouts per prompt
    clip_eps: float = 0.2
    kl_beta: float = 0.04
    inner_epochs: int = 4              # μ PPO epochs per rollout batch
    rollout_temperature: float = 1.0
    rollout_top_p: float = 1.0
    rollout_top_k: int = 0
    max_new_tokens: int = 512
    w_format: float = 0.2
    w_acc: float = 1.0

    # Optimizer
    lr: float = 1e-6
    wd: float = 0.01
    betas: tuple[float, float] = (0.9, 0.95)
    warmup_steps: int = 20
    total_steps: int = 1000
    prompt_batch: int = 4              # distinct prompts per step
    micro_bsz: int = 4                 # training-forward microbatch size
    grad_accum_steps: int = 1
    max_grad_norm: float = 1.0

    # Misc
    dtype: str = "bfloat16"            # "float32" | "float16" | "bfloat16"
    device: str = "cuda"
    seed: int = 0
    log_every: int = 1
    save_every: int = 100
    wandb_project: str | None = None
    run_name: str | None = None
    ref_resync_every: int | None = None  # None = frozen reference forever
    use_autocast: bool = True

    def to_dict(self) -> dict:
        return asdict(self)
