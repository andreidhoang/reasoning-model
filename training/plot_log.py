"""Plot training metrics from a tee'd stdout log.

Usage:
    python -m reasoning_model.training.plot_log ./runs/grpo-gsm8k/train.log
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

_STEP_RE = re.compile(r"\[step\s+(\d+)\]")
_KV_RE = re.compile(r"([\w/_]+)=(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)")


def parse_log(path: str | Path) -> dict[str, list[tuple[int, float]]]:
    series: dict[str, list[tuple[int, float]]] = {}
    with open(path) as f:
        for line in f:
            m_step = _STEP_RE.search(line)
            if not m_step:
                continue
            step = int(m_step.group(1))
            for k, v in _KV_RE.findall(line):
                if k == "step":
                    continue
                series.setdefault(k, []).append((step, float(v)))
    return series


def main() -> None:
    if len(sys.argv) < 2:
        print("usage: python -m reasoning_model.training.plot_log <train.log>")
        sys.exit(1)
    log_path = sys.argv[1]
    out_path = Path(log_path).with_suffix(".png")

    series = parse_log(log_path)
    if not series:
        print(f"no step-lines parsed from {log_path}")
        sys.exit(1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [
        ("reward", ["reward/mean", "reward/acc_frac", "reward/format_frac"]),
        ("loss", ["pg_loss", "kl_loss", "total_loss"]),
        ("ppo health", ["ratio_mean", "ratio_clip_frac", "kl_mean"]),
        ("length / entropy", ["resp_len/mean", "eos_frac", "entropy"]),
        ("optim", ["grad_norm", "lr"]),
    ]
    panels = [(title, [k for k in keys if k in series]) for title, keys in panels]
    panels = [p for p in panels if p[1]]

    fig, axes = plt.subplots(len(panels), 1, figsize=(10, 3 * len(panels)), sharex=True)
    if len(panels) == 1:
        axes = [axes]
    for ax, (title, keys) in zip(axes, panels):
        for k in keys:
            xs, ys = zip(*series[k])
            ax.plot(xs, ys, label=k, linewidth=1.3)
        ax.set_title(title)
        ax.legend(fontsize=8, loc="best")
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("step")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
