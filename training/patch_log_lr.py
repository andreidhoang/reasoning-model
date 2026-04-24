"""One-shot patcher: rewrite ``lr=0.0000`` in a train.log with the true lr
that the scheduler produced at that step.

Reason: the logger used to format floats at 4 decimals, so base_lr=1e-6
printed as 0.0000 for every step. Training was correct; only the display
was wrong. This script replays the exact SequentialLR(LinearLR + Cosine)
schedule used by GRPOTrainer and writes the correct value back into the
log so plot_log can render the lr panel.

Usage:
    python -m reasoning_model.training.patch_log_lr <log> --lr <base_lr> \\
           --warmup-steps <N> --total-steps <M>
"""
from __future__ import annotations

import argparse
import re

import torch

_STEP_RE = re.compile(r"\[step\s+(\d+)\]")
_LR_RE = re.compile(r"\blr=[\d.\-eE+]+")


def build_schedule(base_lr: float, warmup_steps: int, total_steps: int,
                   start_factor: float = 0.1) -> list[float]:
    """Return lr[0..total_steps-1] as produced by the trainer's scheduler."""
    p = torch.zeros(1, requires_grad=True)
    opt = torch.optim.AdamW([p], lr=base_lr)
    warmup = torch.optim.lr_scheduler.LinearLR(
        opt, start_factor=start_factor, end_factor=1.0,
        total_iters=max(1, warmup_steps),
    )
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, total_steps - warmup_steps),
    )
    sched = torch.optim.lr_scheduler.SequentialLR(
        opt, schedulers=[warmup, cosine], milestones=[warmup_steps],
    )
    lrs: list[float] = []
    for _ in range(total_steps):
        lrs.append(opt.param_groups[0]["lr"])
        # dummy step so sched advances
        (p * 2).sum().backward()
        opt.step(); sched.step(); opt.zero_grad()
    return lrs


def patch(path: str, lrs: list[float]) -> None:
    with open(path) as f:
        lines = f.readlines()
    out: list[str] = []
    for line in lines:
        m = _STEP_RE.search(line)
        if m:
            step = int(m.group(1))
            if 1 <= step <= len(lrs):
                line = _LR_RE.sub(f"lr={lrs[step - 1]:.2e}", line)
        out.append(line)
    with open(path, "w") as f:
        f.writelines(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--warmup-steps", type=int, required=True)
    ap.add_argument("--total-steps", type=int, required=True)
    ap.add_argument("--start-factor", type=float, default=0.1)
    args = ap.parse_args()
    lrs = build_schedule(args.lr, args.warmup_steps, args.total_steps,
                         start_factor=args.start_factor)
    patch(args.log, lrs)
    print(f"patched {args.log} with {len(lrs)} lr values "
          f"(step 1: {lrs[0]:.2e}, step {len(lrs)}: {lrs[-1]:.2e})")


if __name__ == "__main__":
    main()
