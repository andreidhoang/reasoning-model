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

    # Each panel has its own scale; group only metrics that are directly comparable.
    panels = [
        # (title, ylabel, [keys], ylim_or_None)
        ("reward signals", "value",
         ["reward/mean", "reward/acc_frac", "reward/format_frac", "reward/std"], (0.0, 1.3)),
        ("losses", "loss",
         ["pg_loss", "kl_loss", "total_loss"], None),
        ("policy ratio (should stay ≈1.0)", "ratio",
         ["ratio_mean"], (0.985, 1.015)),
        ("KL to reference + clip fraction", "value",
         ["kl_mean", "ratio_clip_frac"], None),
        ("response length (tokens)", "tokens",
         ["resp_len/mean", "resp_len/p95"], None),
        ("eos_frac + entropy", "value",
         ["eos_frac", "entropy"], (0.0, 1.2)),
        ("gradient norm (pre-clip)", "grad_norm", ["grad_norm"], None),
        ("learning rate", "lr", ["lr"], None),
    ]
    panels = [(title, ylabel, [k for k in keys if k in series], ylim)
              for (title, ylabel, keys, ylim) in panels]
    panels = [p for p in panels if p[2]]

    n = len(panels)
    ncols = 2
    nrows = (n + 1) // 2
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 2.4 * nrows), sharex=True)
    axes = axes.flatten() if nrows > 1 else ([axes] if ncols == 1 else list(axes))

    for ax, (title, ylabel, keys, ylim) in zip(axes, panels):
        for k in keys:
            xs, ys = zip(*series[k])
            ax.plot(xs, ys, label=k, linewidth=1.2, alpha=0.9)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="best")
        if ylim is not None:
            ax.set_ylim(*ylim)
        if title.startswith("policy ratio"):
            ax.axhline(1.0, color="k", alpha=0.3, linewidth=0.6, linestyle="--")
        if title.startswith("reward"):
            # reward ceiling (format max=1.0, total can exceed via composite)
            ax.axhline(1.0, color="k", alpha=0.2, linewidth=0.5, linestyle=":")

    # hide any unused axes
    for ax in axes[n:]:
        ax.axis("off")

    for ax in axes[-ncols:]:
        ax.set_xlabel("step", fontsize=8)

    title = Path(log_path).parent.name
    fig.suptitle(f"GRPO training — {title}", fontsize=12, y=0.995)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
