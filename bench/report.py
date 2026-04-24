"""
Aggregate benchmark JSONs into one unified Markdown report with PNG charts.

Inputs:  a list of (engine_config, BenchmarkReport-dict) pairs — each produced
         by `reasoning_model.perf.benchmark` with a specific engine-level config
         (dtype, compile_mode, max_cache_len).
Outputs: `unified_report.md` + `charts/*.png` under the chosen output dir.
"""

from __future__ import annotations

import json
import os
import statistics
from dataclasses import dataclass
from glob import glob
from typing import Optional

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _HAS_MPL = True
except ImportError:  # pragma: no cover - handled by orchestrator
    _HAS_MPL = False


# =====================================================================================
# Data model
# =====================================================================================

@dataclass
class EngineConfig:
    dtype: str
    compile_mode: str   # "none" | "default" | "reduce-overhead" | "max-autotune"
    max_cache_len: int

    @property
    def label(self) -> str:
        return f"{self.dtype}/{self.compile_mode}/c{self.max_cache_len}"

    @property
    def slug(self) -> str:
        return f"{self.dtype}_{self.compile_mode}_c{self.max_cache_len}"


@dataclass
class RunRecord:
    engine: EngineConfig
    report: dict  # the JSON dict produced by perf.benchmark (BenchmarkReport)
    json_path: str


# =====================================================================================
# Loading
# =====================================================================================

def load_runs(json_paths: list[str]) -> list[RunRecord]:
    runs: list[RunRecord] = []
    for p in json_paths:
        with open(p) as f:
            d = json.load(f)
        eng = d.get("_engine", {})
        ec = EngineConfig(
            dtype=eng.get("dtype", d.get("dtype", "unknown")),
            compile_mode=eng.get("compile_mode", "none"),
            max_cache_len=int(eng.get("max_cache_len", 0)),
        )
        runs.append(RunRecord(engine=ec, report=d, json_path=p))
    return runs


def load_runs_from_dir(directory: str) -> list[RunRecord]:
    return load_runs(sorted(glob(os.path.join(directory, "*.json"))))


# =====================================================================================
# Chart helpers
# =====================================================================================

def _ensure_charts_dir(charts_dir: str) -> None:
    os.makedirs(charts_dir, exist_ok=True)


def _by_cell(runs: list[RunRecord], prompt_len: int, gen_len: int):
    """Yield (run, trial) for trials matching prompt_len and gen_len, sorted by batch."""
    for r in runs:
        trials = [
            t for t in r.report["trials"]
            if t["prompt_len"] == prompt_len and t["gen_len"] == gen_len
        ]
        trials.sort(key=lambda t: t["batch_size"])
        yield r, trials


def _chart_line_vs_batch(runs, metric_key: str, ylabel: str, title: str,
                         out_path: str, prompt_len: int, gen_len: int,
                         ylog: bool = False) -> Optional[str]:
    if not _HAS_MPL:
        return None
    fig, ax = plt.subplots(figsize=(8, 5))
    plotted = False
    for r, trials in _by_cell(runs, prompt_len, gen_len):
        if not trials:
            continue
        xs = [t["batch_size"] for t in trials]
        ys = [t[metric_key] for t in trials if t.get(metric_key) is not None]
        if len(ys) != len(xs):
            continue
        ax.plot(xs, ys, marker="o", label=r.engine.label)
        plotted = True
    if not plotted:
        plt.close(fig)
        return None
    ax.set_xlabel("batch size")
    ax.set_ylabel(ylabel)
    ax.set_title(f"{title}  (L_p={prompt_len}, L_g={gen_len})")
    if ylog:
        ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def _chart_power_vs_batch(runs, out_path: str, prompt_len: int, gen_len: int) -> Optional[str]:
    """Power is per-run (not per-trial). Plot one point per engine config at mean(power)."""
    if not _HAS_MPL:
        return None
    labels, powers = [], []
    for r in runs:
        p = (r.report.get("power") or {}).get("power_mean_w")
        if p is None:
            continue
        labels.append(r.engine.label)
        powers.append(p)
    if not labels:
        return None
    fig, ax = plt.subplots(figsize=(max(8, 0.5 * len(labels) + 4), 5))
    ax.bar(range(len(labels)), powers, color="steelblue")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("mean GPU power (W)")
    ax.set_title("Mean GPU power during measured window")
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def _chart_engine_bars(runs, metric_getter, ylabel: str, title: str, out_path: str
                       ) -> Optional[str]:
    """One bar per engine config (using summarized best/representative value)."""
    if not _HAS_MPL:
        return None
    labels, vals = [], []
    for r in runs:
        v = metric_getter(r)
        if v is None:
            continue
        labels.append(r.engine.label)
        vals.append(v)
    if not labels:
        return None
    fig, ax = plt.subplots(figsize=(max(8, 0.5 * len(labels) + 4), 5))
    ax.bar(range(len(labels)), vals, color="indianred")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


# =====================================================================================
# Summarization helpers
# =====================================================================================

def _pick_trial(report: dict, prompt_len: int, gen_len: int, batch_size: int
                ) -> Optional[dict]:
    for t in report["trials"]:
        if (t["prompt_len"] == prompt_len and t["gen_len"] == gen_len
                and t["batch_size"] == batch_size):
            return t
    return None


def _best_tpot_trial(report: dict) -> Optional[dict]:
    trials = report.get("trials", [])
    return min(trials, key=lambda t: t["decode_ms_per_token_p50"]) if trials else None


def _fmt(v, p=2):
    if v is None or (isinstance(v, float) and not (v == v)):  # None or NaN
        return "—"
    if isinstance(v, float):
        return f"{v:.{p}f}"
    return str(v)


# =====================================================================================
# Markdown rendering
# =====================================================================================

def render_markdown(runs: list[RunRecord], out_md: str, charts_dir: str) -> str:
    """Write the unified report and return its path."""
    _ensure_charts_dir(charts_dir)
    charts_rel = os.path.relpath(charts_dir, start=os.path.dirname(out_md))

    lines: list[str] = []
    push = lines.append

    # ---- Header -----------------------------------------------------------
    push("# Unified Inference Performance Report")
    push("")

    # ---- Environment ------------------------------------------------------
    env_src = runs[0].report if runs else {}
    push("## Environment")
    push("")
    push(f"- **GPU**: {env_src.get('gpu_name', '?')}")
    arch = env_src.get('gpu_arch') or env_src.get('arch')
    if arch:
        push(f"- **Architecture**: {arch}")
    sm = env_src.get('gpu_sm_version') or env_src.get('sm_version')
    if sm:
        push(f"- **SM version**: {sm}")
    mem_type = env_src.get('gpu_memory_type') or env_src.get('memory_type')
    if mem_type:
        push(f"- **Memory type**: {mem_type}")
    pt = env_src.get("gpu_peak_tflops")
    pb = env_src.get("gpu_peak_bandwidth_gb_s")
    push(f"- **Peak bf16 compute**: {_fmt(pt, 1)} TFLOPS")
    push(f"- **Peak HBM bandwidth**: {_fmt(pb, 0)} GB/s")
    push(f"- **Model**: {env_src.get('model_name', '?')}  ({env_src.get('n_params', 0)/1e9:.3f}B params)")
    push(f"- **Engine configs tested**: {len(runs)}")
    push("")

    # ---- Headline numbers -------------------------------------------------
    push("## Headline numbers")
    push("")
    if runs:
        best_tps = max(
            ((r, max(t["aggregate_tps"] for t in r.report["trials"])) for r in runs),
            key=lambda x: x[1],
        )
        best_ttft = min(
            ((r, min(t["ttft_ms_p50"] for t in r.report["trials"])) for r in runs),
            key=lambda x: x[1],
        )
        best_mfu = max(
            ((r, max((t["mfu_prefill"] or 0) for t in r.report["trials"])) for r in runs),
            key=lambda x: x[1],
        )
        best_mbu = max(
            ((r, max((t["mbu_decode"] or 0) for t in r.report["trials"])) for r in runs),
            key=lambda x: x[1],
        )
        push("| Metric | Winner (dtype/compile/cache) | Value |")
        push("|---|---|---|")
        push(f"| Aggregate tok/s (peak) | `{best_tps[0].engine.label}` | {_fmt(best_tps[1], 1)} |")
        push(f"| TTFT p50 (min) | `{best_ttft[0].engine.label}` | {_fmt(best_ttft[1], 1)} ms |")
        push(f"| MFU (peak) | `{best_mfu[0].engine.label}` | {_fmt(100*best_mfu[1], 1)} % |")
        push(f"| MBU (peak) | `{best_mbu[0].engine.label}` | {_fmt(100*best_mbu[1], 1)} % |")
    push("")

    # ---- Config-sweep comparison -----------------------------------------
    push("## Config-sweep comparison")
    push("")
    push("One representative row per engine config. Values pulled from the `(L_p, L_g) "
         "= first-cell` at B=1 and B=max(batch_sizes) where available.")
    push("")
    # Identify reference cell
    ref_lp, ref_lg = None, None
    max_batch = 1
    if runs:
        cfg = runs[0].report["config"]
        ref_lp = cfg["prompt_lens"][0]
        ref_lg = cfg["gen_lens"][0]
        max_batch = max(cfg["batch_sizes"])

    push(f"_Reference cell: L_p={ref_lp}, L_g={ref_lg}._")
    push("")
    push("| dtype | compile | cache | TPOT@B=1 (ms) | tok/s@B=1 | tok/s@B=max | MFU% | MBU% | VRAM@B=max (MB) | Power mean (W) |")
    push("|---|---|---|---|---|---|---|---|---|---|")
    for r in runs:
        t_b1 = _pick_trial(r.report, ref_lp, ref_lg, 1) if ref_lp else None
        t_bm = _pick_trial(r.report, ref_lp, ref_lg, max_batch) if ref_lp else None
        pw = (r.report.get("power") or {}).get("power_mean_w")
        mfu = t_b1["mfu_prefill"] if (t_b1 and t_b1.get("mfu_prefill") is not None) else None
        mbu = t_b1["mbu_decode"] if (t_b1 and t_b1.get("mbu_decode") is not None) else None
        push(
            f"| {r.engine.dtype} | {r.engine.compile_mode} | {r.engine.max_cache_len} | "
            f"{_fmt(t_b1['decode_ms_per_token_p50'] if t_b1 else None, 2)} | "
            f"{_fmt(t_b1['decode_throughput'] if t_b1 else None, 1)} | "
            f"{_fmt(t_bm['aggregate_tps'] if t_bm else None, 1)} | "
            f"{_fmt(100*mfu if mfu is not None else None, 1)} | "
            f"{_fmt(100*mbu if mbu is not None else None, 1)} | "
            f"{_fmt(t_bm['peak_vram_mb'] if t_bm else None, 0)} | "
            f"{_fmt(pw, 1)} |"
        )
    push("")

    # Bars: tok/s@B=1 and MBU by engine config
    if ref_lp is not None:
        p1 = os.path.join(charts_dir, "bars_tps_b1.png")
        ok = _chart_engine_bars(
            runs,
            lambda r, lp=ref_lp, lg=ref_lg: (
                (_pick_trial(r.report, lp, lg, 1) or {}).get("decode_throughput")
            ),
            "decode tok/s (B=1)", "Decode tok/s at B=1 (higher is better)", p1,
        )
        if ok:
            push(f"![tok/s B=1]({charts_rel}/bars_tps_b1.png)")
            push("")

        p2 = os.path.join(charts_dir, "bars_mbu.png")
        ok = _chart_engine_bars(
            runs,
            lambda r, lp=ref_lp, lg=ref_lg: (
                (_pick_trial(r.report, lp, lg, 1) or {}).get("mbu_decode")
            ),
            "MBU (0..1)", "Memory-bandwidth utilization (decode, B=1)", p2,
        )
        if ok:
            push(f"![MBU]({charts_rel}/bars_mbu.png)")
            push("")

    # ---- Scaling charts ---------------------------------------------------
    push("## Scaling charts")
    push("")
    if ref_lp is not None:
        chart_specs = [
            ("ttft_ms_p50",           "TTFT p50 (ms)",         "TTFT vs batch",           "scaling_ttft.png", False),
            ("decode_ms_per_token_p50", "TPOT p50 (ms/tok)",   "TPOT vs batch",           "scaling_tpot.png", False),
            ("aggregate_tps",         "aggregate tok/s",       "Aggregate tok/s vs batch", "scaling_aggtps.png", False),
            ("mfu_prefill",           "MFU (0..1)",            "MFU vs batch",            "scaling_mfu.png", False),
            ("mbu_decode",            "MBU (0..1)",            "MBU vs batch",            "scaling_mbu.png", False),
            ("peak_vram_mb",          "peak VRAM (MB)",        "VRAM vs batch",           "scaling_vram.png", False),
        ]
        for metric, ylab, title, fname, ylog in chart_specs:
            path = os.path.join(charts_dir, fname)
            ok = _chart_line_vs_batch(runs, metric, ylab, title, path, ref_lp, ref_lg, ylog)
            if ok:
                push(f"**{title}**")
                push("")
                push(f"![{title}]({charts_rel}/{fname})")
                push("")

        # Power
        pw_path = os.path.join(charts_dir, "power_bars.png")
        ok = _chart_power_vs_batch(runs, pw_path, ref_lp, ref_lg)
        if ok:
            push("**Mean GPU power (W) per engine config**")
            push("")
            push(f"![power]({charts_rel}/power_bars.png)")
            push("")

    # ---- Full sweep table -------------------------------------------------
    push("## Full sweep")
    push("")
    push("| engine | L_p | L_g | B | TTFT p50 (ms) | TPOT p50 (ms) | TPOT p95 (ms) | tok/s | agg tok/s | MFU% | MBU% | VRAM (MB) |")
    push("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in runs:
        for t in r.report["trials"]:
            push(
                f"| `{r.engine.label}` | {t['prompt_len']} | {t['gen_len']} | {t['batch_size']} | "
                f"{_fmt(t['ttft_ms_p50'], 1)} | {_fmt(t['decode_ms_per_token_p50'], 2)} | "
                f"{_fmt(t['decode_ms_per_token_p95'], 2)} | {_fmt(t['decode_throughput'], 1)} | "
                f"{_fmt(t['aggregate_tps'], 1)} | "
                f"{_fmt(100*t['mfu_prefill'] if t.get('mfu_prefill') is not None else None, 1)} | "
                f"{_fmt(100*t['mbu_decode'] if t.get('mbu_decode') is not None else None, 1)} | "
                f"{_fmt(t['peak_vram_mb'], 0)} |"
            )
    push("")

    # ---- Output health ----------------------------------------------------
    push("## Output health")
    push("")
    push("| engine | L_p | L_g | B | NaN rate | mean entropy | mean top1 |")
    push("|---|---|---|---|---|---|---|")
    any_nan = False
    for r in runs:
        for t in r.report["trials"]:
            if t.get("nan_rate", 0) > 0:
                any_nan = True
            push(
                f"| `{r.engine.label}` | {t['prompt_len']} | {t['gen_len']} | {t['batch_size']} | "
                f"{_fmt(t.get('nan_rate', 0), 4)} | {_fmt(t.get('mean_entropy'), 3)} | "
                f"{_fmt(t.get('mean_top1_prob'), 3)} |"
            )
    push("")
    if any_nan:
        push("> **Warning**: at least one cell produced NaN/Inf logits — inspect dtype or overflow.")
        push("")

    # ---- Notes ------------------------------------------------------------
    push("## Notes")
    push("")
    push("- All latencies use `torch.cuda.Event` for GPU-side timing (not `time.time()`).")
    push("- Percentiles over `n_trials` measured cells; warmups discarded.")
    push("- MFU = achieved TFLOPS / peak bf16 TFLOPS (prefill, compute-bound).")
    push("- MBU = achieved HBM GB/s / peak HBM GB/s (decode, bandwidth-bound).")
    push("- Peak VRAM reset per cell; reflects steady-state after warmup.")
    push("- Power sampled via `nvidia-smi` at 100 ms intervals between first measured trial and last.")
    push("")

    with open(out_md, "w") as f:
        f.write("\n".join(lines))
    return out_md
