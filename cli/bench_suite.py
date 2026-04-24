"""
Production benchmark suite runner for reasoning_model.

Discovers baseline/optimized benchmark pairs, runs them with subprocess
isolation and timeout protection, compares speedups, and generates a unified
Markdown + JSON report.

Usage::

    # Quick smoke test (~2 min)
    python -m reasoning_model.cli.bench_suite --fast

    # Standard sweep with all discovered pairs
    python -m reasoning_model.cli.bench_suite --preset standard

    # Custom output directory
    python -m reasoning_model.cli.bench_suite --preset thorough --out-dir ./results
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Optional

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from reasoning_model.bench.compare import compare_results, print_comparison
from reasoning_model.bench.discovery import discover_pairs
from reasoning_model.bench.harness import BenchmarkHarness, run_suite
from reasoning_model.bench.peak import measure_peaks
from reasoning_model.bench.protocol import HarnessConfig


# =====================================================================================
# Reporting
# =====================================================================================

def _fmt(x, p=2):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "—"
    if isinstance(x, float):
        return f"{x:.{p}f}"
    return str(x)


def render_suite_report(results: list[dict], out_json: str, out_md: str) -> None:
    """Render a suite-level JSON and Markdown report.

    ``results`` is a list of dicts with keys:
        baseline_name, optimized_name, success, comparison(dict), error
    """
    os.makedirs(os.path.dirname(out_json) if os.path.dirname(out_json) else ".", exist_ok=True)
    os.makedirs(os.path.dirname(out_md) if os.path.dirname(out_md) else ".", exist_ok=True)

    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)

    lines = []
    push = lines.append

    push("# Reasoning Model Benchmark Suite Report")
    push("")
    push(f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    push("")

    # Summary table
    push("## Summary")
    push("")
    push("| Pair | Status | GeoMean TPOT Speedup | Mean Decode tok/s Speedup |")
    push("|---|---|---|---|")
    for r in results:
        comp = r.get("comparison")
        if comp:
            geo = comp.get("geomean_tpot_speedup")
            mean_dt = comp.get("mean_decode_tps_speedup")
            push(f"| {r['baseline_name']} → {r['optimized_name']} | {'PASS' if r['success'] else 'FAIL'} | {_fmt(geo, 2)}x | {_fmt(mean_dt, 2)}x |")
        else:
            push(f"| {r.get('baseline_name','?')} → {r.get('optimized_name','?')} | FAIL | — | — |")
    push("")

    # Per-pair detail
    for r in results:
        push(f"## {r['baseline_name']} → {r['optimized_name']}")
        push("")
        if not r["success"]:
            push(f"**FAILED**: {r.get('error', 'Unknown error')}")
            push("")
            continue
        comp = r.get("comparison", {})
        cells = comp.get("cells", [])
        if cells:
            push("| L_p | L_g | B | TPOT spd | TTFT spd | tok/s spd | MFUΔ% | MBUΔ% | VRAMΔ MB |")
            push("|---|---|---|---|---|---|---|---|---|---|")
            for c in cells:
                push(
                    f"| {c['prompt_len']} | {c['gen_len']} | {c['batch_size']} | "
                    f"{_fmt(c.get('tpot_speedup'), 2)} | {_fmt(c.get('ttft_speedup'), 2)} | "
                    f"{_fmt(c.get('decode_tps_speedup'), 2)} | "
                    f"{_fmt(100*c.get('mfu_delta'), 1)} | {_fmt(100*c.get('mbu_delta'), 1)} | "
                    f"{_fmt(c.get('vram_delta_mb'), 0)} |"
                )
            push("")
        push(f"- **GeoMean TPOT speedup**: {_fmt(comp.get('geomean_tpot_speedup'), 2)}x")
        push(f"- **Mean TPOT speedup**: {_fmt(comp.get('mean_tpot_speedup'), 2)}x")
        push(f"- **Mean decode tok/s speedup**: {_fmt(comp.get('mean_decode_tps_speedup'), 2)}x")
        push("")

    with open(out_md, "w") as f:
        f.write("\n".join(lines))


# =====================================================================================
# Main
# =====================================================================================

def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preset", default="quick", choices=["quick", "standard", "thorough"],
                   help="Benchmark preset (affects sweep axes and trials)")
    p.add_argument("--fast", action="store_true",
                   help="Fast mode: fewer iterations, no profiling, shorter timeouts")
    p.add_argument("--out-dir", default="bench/results",
                   help="Directory for JSON and Markdown reports")
    p.add_argument("--registry-dir", default=None,
                   help="Custom benchmark registry directory")
    p.add_argument("--filter", dest="filter_pat", default=None,
                   help="Glob pattern matching variant names; only matching pairs are run "
                        "(e.g. 'qwen35-*', 'gemma4-*compiled*'). A pair runs if either the "
                        "baseline or any optimized variant matches.")
    p.add_argument("--list", action="store_true",
                   help="List all discovered variants and exit")
    p.add_argument("--skip-failures", action="store_true", default=True,
                   help="Continue suite even if a benchmark fails")
    p.add_argument("--no-skip-failures", dest="skip_failures", action="store_false",
                   help="Abort suite on first benchmark failure")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    out_json = str(out_dir / f"suite_{timestamp}.json")
    out_md = str(out_dir / f"suite_{timestamp}.md")

    # Detect GPU architecture and measure hardware peaks once (cached)
    print("[suite] Detecting GPU architecture ...")
    from reasoning_model.bench.hw_config import get_primary_gpu
    gpu = get_primary_gpu()
    if gpu.device_id >= 0:
        print(f"[suite]   {gpu.summary().replace(chr(10), chr(10)+'[suite]   ')}")

    # Prime the on-disk peak cache; subprocess runners will read it via
    # perf.gpu_peak() → bench.peak.peak_for_utilization() instead of remeasuring.
    print("[suite] Measuring hardware peaks (cached after first run) ...")
    peaks = measure_peaks()
    print(f"[suite] GPU: {peaks['gpu_name']}  arch={peaks.get('arch','?')}  "
          f"compute={peaks['compute_tflops']:.1f} TFLOPS  "
          f"bw={peaks['bandwidth_gb_s']:.1f} GB/s  "
          f"memory={peaks.get('memory_type','?')}")

    # Build harness config: preset picks warmup/trials, --fast disables profiling.
    preset_iters = {
        "quick":    (1, 3),
        "standard": (2, 5),
        "thorough": (2, 10),
    }[args.preset]
    harness_cfg = HarnessConfig(n_warmup=preset_iters[0], n_trials=preset_iters[1])
    if args.fast:
        harness_cfg = harness_cfg.with_fast_mode()

    # Discover pairs
    registry_dir = Path(args.registry_dir) if args.registry_dir else None
    pairs = discover_pairs(registry_dir=registry_dir, include_built_ins=True)
    if not pairs:
        print("[suite] No benchmark pairs discovered. Exiting.", file=sys.stderr)
        return 1

    if args.list:
        print(f"[suite] Discovered {len(pairs)} group(s):")
        for grp in pairs:
            opt_names = [o.name for o in grp.optimized]
            print(f"  {grp.name}  →  {opt_names}")
        return 0

    if args.filter_pat:
        import fnmatch
        pat = args.filter_pat
        def _match(grp):
            if fnmatch.fnmatch(grp.baseline.name, pat):
                return True
            return any(fnmatch.fnmatch(o.name, pat) for o in grp.optimized)
        pairs = [g for g in pairs if _match(g)]
        if not pairs:
            print(f"[suite] No pairs match --filter {pat!r}. Exiting.", file=sys.stderr)
            return 1

    print(f"[suite] Discovered {len(pairs)} baseline/optimized group(s)")
    for grp in pairs:
        opt_names = [o.name for o in grp.optimized]
        print(f"[suite]   {grp.name}  →  {opt_names}")

    # Run suite
    harness = BenchmarkHarness(harness_cfg)
    suite_results: list[dict] = []

    for grp in pairs:
        baseline = grp.baseline
        if not grp.optimized:
            # Standalone variant — run it once, no comparison.
            print(f"\n[suite] Standalone: {baseline.name}")
            bl_result = harness.run(baseline)
            suite_results.append({
                "baseline_name": baseline.name,
                "optimized_name": "(standalone)",
                "success": bl_result.success,
                "error": bl_result.error_message if not bl_result.success else None,
            })
            continue
        for opt in grp.optimized:
            print(f"\n[suite] Pair: {baseline.name} → {opt.name}")
            bl_result = harness.run(baseline)
            if not bl_result.success:
                print(f"[suite] Baseline {baseline.name} FAILED: {bl_result.error_message}")
                suite_results.append({
                    "baseline_name": baseline.name,
                    "optimized_name": opt.name,
                    "success": False,
                    "error": f"baseline failed: {bl_result.error_message}",
                })
                if not args.skip_failures:
                    break
                continue

            opt_result = harness.run(opt)
            if not opt_result.success:
                print(f"[suite] Optimized {opt.name} FAILED: {opt_result.error_message}")
                suite_results.append({
                    "baseline_name": baseline.name,
                    "optimized_name": opt.name,
                    "success": False,
                    "error": f"optimized failed: {opt_result.error_message}",
                })
                if not args.skip_failures:
                    break
                continue

            comp = compare_results(bl_result, opt_result)
            print_comparison(comp)

            suite_results.append({
                "baseline_name": baseline.name,
                "optimized_name": opt.name,
                "success": True,
                "comparison": {
                    "cells": [{
                        "prompt_len": c.prompt_len,
                        "gen_len": c.gen_len,
                        "batch_size": c.batch_size,
                        "tpot_speedup": c.tpot_speedup,
                        "ttft_speedup": c.ttft_speedup,
                        "decode_tps_speedup": c.decode_tps_speedup,
                        "mfu_delta": c.mfu_delta,
                        "mbu_delta": c.mbu_delta,
                        "vram_delta_mb": c.vram_delta_mb,
                    } for c in comp.cells],
                    "mean_tpot_speedup": comp.mean_tpot_speedup,
                    "geomean_tpot_speedup": comp.geomean_tpot_speedup,
                    "mean_decode_tps_speedup": comp.mean_decode_tps_speedup,
                },
            })

    # Render report
    render_suite_report(suite_results, out_json, out_md)
    print(f"\n[suite] Report written:")
    print(f"[suite]   JSON → {out_json}")
    print(f"[suite]   Markdown → {out_md}")

    # Exit code
    all_pass = all(r["success"] for r in suite_results)
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
