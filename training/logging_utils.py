"""Tiny logging wrapper: wandb if configured, stdout fallback otherwise."""
from __future__ import annotations

import os
from collections import defaultdict


def _fmt_num(v) -> str:
    """Format a metric value: 4 decimals for 'normal' magnitudes, scientific
    notation for very small non-zero values so lr=1e-6 doesn't print as 0.0000."""
    if not isinstance(v, float):
        return str(v)
    av = abs(v)
    if av == 0.0 or av >= 5e-5:
        return f"{v:.4f}"
    return f"{v:.2e}"


class Logger:
    def __init__(self, *, project: str | None = None, run_name: str | None = None,
                 cfg: dict | None = None):
        self._wandb = None
        if project is not None and os.environ.get("WANDB_API_KEY"):
            try:
                import wandb
                self._wandb = wandb.init(project=project, name=run_name, config=cfg or {})
            except Exception as e:  # noqa: BLE001
                print(f"[logger] wandb init failed: {e}; falling back to stdout")
                self._wandb = None

    def log(self, metrics: dict, step: int) -> None:
        if self._wandb is not None:
            self._wandb.log(metrics, step=step)
        # Always print a one-liner so runs without wandb are debuggable.
        flat = " ".join(f"{k}={_fmt_num(v)}" for k, v in metrics.items())
        print(f"[step {step:>5}] {flat}", flush=True)

    def finish(self) -> None:
        if self._wandb is not None:
            self._wandb.finish()


class MetricAcc:
    """Running-mean accumulator for inner-epoch metrics."""

    def __init__(self):
        self._sum: dict[str, float] = defaultdict(float)
        self._n: dict[str, int] = defaultdict(int)

    def add(self, **kwargs) -> None:
        for k, v in kwargs.items():
            if v is None:
                continue
            self._sum[k] += float(v)
            self._n[k] += 1

    def mean(self) -> dict[str, float]:
        return {k: (self._sum[k] / max(self._n[k], 1)) for k in self._sum}
