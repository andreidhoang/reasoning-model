"""
Baseline vs Optimized comparison and speedup computation.

Given two ``BenchmarkResult`` objects (or their raw report dicts), compute
speedups and deltas for every metric that matters for inference.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import asdict, dataclass, field
from typing import Optional

from reasoning_model.bench.protocol import BenchmarkResult


# =====================================================================================
# Per-cell comparison
# =====================================================================================

@dataclass
class CellComparison:
    """Comparison for one (prompt_len, gen_len, batch_size) cell."""

    prompt_len: int
    gen_len: int
    batch_size: int

    # Latency speedups: baseline / optimized (higher = faster)
    ttft_speedup: Optional[float] = None
    tpot_speedup: Optional[float] = None
    e2e_speedup: Optional[float] = None

    # Throughput speedups: optimized / baseline (higher = faster)
    decode_tps_speedup: Optional[float] = None
    aggregate_tps_speedup: Optional[float] = None

    # Utilization deltas (absolute, not ratio)
    mfu_delta: Optional[float] = None       # optimized - baseline
    mbu_delta: Optional[float] = None
    vram_delta_mb: Optional[float] = None   # optimized - baseline (negative = saved)

    # Health
    nan_rate_delta: Optional[float] = None

    @property
    def headline_speedup(self) -> Optional[float]:
        """Best single number to represent this cell: TPOT speedup if available."""
        return self.tpot_speedup


# =====================================================================================
# Variant-level comparison
# =====================================================================================

@dataclass
class VariantComparison:
    """Comparison of one optimized variant against its baseline."""

    baseline_name: str
    optimized_name: str
    cells: list[CellComparison] = field(default_factory=list)

    # Aggregates
    mean_tpot_speedup: Optional[float] = None
    geomean_tpot_speedup: Optional[float] = None
    mean_decode_tps_speedup: Optional[float] = None

    def compute_aggregates(self) -> None:
        """Compute mean/geomean speedups across all cells."""
        self.mean_tpot_speedup = _mean([c.tpot_speedup for c in self.cells])
        self.geomean_tpot_speedup = _geomean([c.tpot_speedup for c in self.cells])
        self.mean_decode_tps_speedup = _mean([c.decode_tps_speedup for c in self.cells])


# =====================================================================================
# Math helpers
# =====================================================================================

def _mean(values: list[Optional[float]]) -> Optional[float]:
    cleaned = [v for v in values if v is not None and v > 0 and math.isfinite(v)]
    return statistics.mean(cleaned) if cleaned else None


def _geomean(values: list[Optional[float]]) -> Optional[float]:
    cleaned = [v for v in values if v is not None and v > 0 and math.isfinite(v)]
    if not cleaned:
        return None
    log_sum = sum(math.log(v) for v in cleaned)
    return math.exp(log_sum / len(cleaned))


def _safe_div(a: Optional[float], b: Optional[float]) -> Optional[float]:
    if a is None or b is None:
        return None
    if b == 0 or not math.isfinite(b):
        return None
    return a / b


def _safe_sub(a: Optional[float], b: Optional[float]) -> Optional[float]:
    if a is None or b is None:
        return None
    return a - b


# =====================================================================================
# Core comparison logic
# =====================================================================================

def _find_cell(trials: list[dict], prompt_len: int, gen_len: int, batch_size: int) -> Optional[dict]:
    for t in trials:
        if (t["prompt_len"] == prompt_len and
                t["gen_len"] == gen_len and
                t["batch_size"] == batch_size):
            return t
    return None


def compare_results(baseline_result: BenchmarkResult,
                    optimized_result: BenchmarkResult) -> VariantComparison:
    """Compute a full ``VariantComparison`` from two harness results."""
    comp = VariantComparison(
        baseline_name=baseline_result.variant_name,
        optimized_name=optimized_result.variant_name,
    )

    b_report = baseline_result.report or {}
    o_report = optimized_result.report or {}
    b_trials = b_report.get("trials", [])
    o_trials = o_report.get("trials", [])

    # Use baseline cells as the reference set
    for bt in b_trials:
        pl, gl, bs = bt["prompt_len"], bt["gen_len"], bt["batch_size"]
        ot = _find_cell(o_trials, pl, gl, bs)
        if ot is None:
            continue

        # Latency: speedup = baseline / optimized (lower latency is better)
        ttft_sp = _safe_div(bt.get("ttft_ms_p50"), ot.get("ttft_ms_p50"))
        tpot_sp = _safe_div(bt.get("decode_ms_per_token_p50"), ot.get("decode_ms_per_token_p50"))
        e2e_sp = _safe_div(bt.get("e2e_ms_p50"), ot.get("e2e_ms_p50"))

        # Throughput: speedup = optimized / baseline (higher throughput is better)
        dt_sp = _safe_div(ot.get("decode_throughput"), bt.get("decode_throughput"))
        at_sp = _safe_div(ot.get("aggregate_tps"), bt.get("aggregate_tps"))

        # Utilization deltas
        mfu_d = _safe_sub(ot.get("mfu_prefill"), bt.get("mfu_prefill"))
        mbu_d = _safe_sub(ot.get("mbu_decode"), bt.get("mbu_decode"))
        vram_d = _safe_sub(ot.get("peak_vram_mb"), bt.get("peak_vram_mb"))

        nan_d = _safe_sub(ot.get("nan_rate", 0), bt.get("nan_rate", 0))

        comp.cells.append(CellComparison(
            prompt_len=pl, gen_len=gl, batch_size=bs,
            ttft_speedup=ttft_sp,
            tpot_speedup=tpot_sp,
            e2e_speedup=e2e_sp,
            decode_tps_speedup=dt_sp,
            aggregate_tps_speedup=at_sp,
            mfu_delta=mfu_d,
            mbu_delta=mbu_d,
            vram_delta_mb=vram_d,
            nan_rate_delta=nan_d,
        ))

    comp.compute_aggregates()
    return comp


def print_comparison(comp: VariantComparison) -> None:
    """Pretty-print a comparison to stdout."""
    bar = "─" * 90
    print()
    print(bar)
    print(f"  Comparison: {comp.baseline_name}  →  {comp.optimized_name}")
    print(bar)
    header = (f"  {'L_p':>5} {'L_g':>4} {'B':>3} │"
              f" {'TPOT_spd':>8} {'TTFT_spd':>8} {'tok/s_spd':>9} │"
              f" {'MFUΔ%':>6} {'MBUΔ%':>6} │"
              f" {'VRAMΔ_MB':>9}")
    print(header)
    print(bar)
    for c in comp.cells:
        print(f"  {c.prompt_len:>5} {c.gen_len:>4} {c.batch_size:>3} │"
              f" {_fmt(c.tpot_speedup, 8, 2)} {_fmt(c.ttft_speedup, 8, 2)} {_fmt(c.decode_tps_speedup, 9, 2)} │"
              f" {_fmt(100*c.mfu_delta, 6, 1)} {_fmt(100*c.mbu_delta, 6, 1)} │"
              f" {_fmt(c.vram_delta_mb, 9, 0)}")
    print(bar)
    print(f"  Mean TPOT speedup:   {_fmt(comp.mean_tpot_speedup, 4, 2)}x")
    print(f"  GeoMean TPOT speedup: {_fmt(comp.geomean_tpot_speedup, 4, 2)}x")
    print(f"  Mean decode tok/s speedup: {_fmt(comp.mean_decode_tps_speedup, 4, 2)}x")
    print(bar)


def _fmt(x, w=8, p=2):
    if x is None:
        return f"{'-':>{w}}"
    if isinstance(x, float) and not math.isfinite(x):
        return f"{'NaN':>{w}}"
    return f"{x:>{w}.{p}f}"
