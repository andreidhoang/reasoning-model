"""
Distributed benchmark CLI for reasoning_model.

Runs multi-GPU communication micro-benchmarks and distributed inference
benchmarks, then aggregates scaling efficiency and bandwidth reports.

Usage::

    # Communication benchmarks (all-reduce, all-gather, p2p, etc.)
    python -m reasoning_model.cli.bench_dist comm --nproc 4

    # Multi-GPU peak measurements (NVLink, NCCL peak, H2D)
    python -m reasoning_model.cli.bench_dist peak --nproc 4

    # Distributed inference scaling (TP / PP)
    python -m reasoning_model.cli.bench_dist inference \
        --model-path /path/to/gemma4 --parallelism tp --nproc 4
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from reasoning_model.bench.dist_harness import DistributedHarness, DistBenchmarkConfig


# =====================================================================================
# Subcommands
# =====================================================================================

def cmd_comm(args) -> int:
    cfg = DistBenchmarkConfig(
        nproc_per_node=args.nproc,
        nnodes=args.nnodes,
        timeout_s=args.timeout,
    )
    harness = DistributedHarness(cfg)
    result = harness.run_module("reasoning_model.bench.dist_comm")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / f"dist_comm_{args.nproc}gpu.json"
    with open(out_json, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\n[dist] Communication report → {out_json}")

    if result.get("success"):
        _print_comm_summary(result)
        return 0
    else:
        print(f"[dist] FAILED: {result.get('error')}")
        return 1


def cmd_peak(args) -> int:
    cfg = DistBenchmarkConfig(
        nproc_per_node=args.nproc,
        nnodes=args.nnodes,
        timeout_s=args.timeout,
    )
    harness = DistributedHarness(cfg)
    result = harness.run_module("reasoning_model.bench.dist_peak")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / f"dist_peak_{args.nproc}gpu.json"
    with open(out_json, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\n[dist] Peak report → {out_json}")

    if result.get("success"):
        _print_peak_summary(result)
        return 0
    else:
        print(f"[dist] FAILED: {result.get('error')}")
        return 1


def cmd_inference(args) -> int:
    cfg = DistBenchmarkConfig(
        nproc_per_node=args.nproc,
        nnodes=args.nnodes,
        timeout_s=args.timeout,
    )
    harness = DistributedHarness(cfg)
    extra = [
        "--model-path", args.model_path,
        "--parallelism", args.parallelism,
        "--preset", args.preset,
    ]
    result = harness.run_module("reasoning_model.bench.dist_inference_bench", extra)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / f"dist_inference_{args.parallelism}_{args.nproc}gpu.json"
    with open(out_json, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\n[dist] Inference report → {out_json}")
    return 0 if result.get("success") else 1


# =====================================================================================
# Pretty printers
# =====================================================================================

def _print_comm_summary(result: dict) -> None:
    print("\n" + "=" * 80)
    print("  Communication Benchmark Summary")
    print("=" * 80)
    ws = result.get("world_size", "?")
    print(f"  World size: {ws}")
    for op in ("all_reduce", "all_gather", "reduce_scatter"):
        data = result.get(op, [])
        if not data:
            continue
        # Pick the largest message size as the "peak"
        peak = max(data, key=lambda x: x.get("msg_size_bytes", 0))
        print(f"\n  {op}")
        print(f"    Peak bus BW @ {peak['msg_size_bytes'] / 1024 ** 2:.1f} MiB: {peak['bus_bw_gb_s']} GB/s")
        print(f"    Latency: {peak['latency_ms']} ms")
    p2p = result.get("p2p", [])
    if p2p:
        peak = max(p2p, key=lambda x: x.get("msg_size_bytes", 0))
        print(f"\n  p2p")
        print(f"    Peak bidir BW @ {peak['msg_size_bytes'] / 1024 ** 2:.1f} MiB: {peak['bidir_bw_gb_s']} GB/s")
    print("=" * 80)


def _print_peak_summary(result: dict) -> None:
    print("\n" + "=" * 80)
    print("  Multi-GPU Peak Bandwidth Summary")
    print("=" * 80)
    nccl = result.get("nccl_allreduce_peak_gb_s")
    if nccl:
        print(f"  NCCL all-reduce peak bus BW: {nccl} GB/s")
    p2p = result.get("p2p_matrix_gb_s", {})
    if p2p:
        print(f"  P2P peak:")
        for k, v in p2p.items():
            print(f"    {k}: {v} GB/s")
    h2d = result.get("h2d_gb_s", {})
    if h2d:
        print(f"  Host-to-device peak:")
        for k, v in h2d.items():
            print(f"    {k}: {v} GB/s")
    print("=" * 80)


# =====================================================================================
# CLI
# =====================================================================================

def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    def _add_common(sp):
        sp.add_argument("--nproc", type=int, default=1,
                        help="Number of processes per node (typically = local GPUs)")
        sp.add_argument("--nnodes", type=int, default=1,
                        help="Number of nodes")
        sp.add_argument("--timeout", type=int, default=300,
                        help="Timeout per benchmark in seconds")
        sp.add_argument("--out-dir", default="bench/results_dist",
                        help="Output directory for JSON reports")
        return sp

    comm_p = _add_common(sub.add_parser("comm", help="NCCL communication micro-benchmarks"))
    comm_p.set_defaults(func=cmd_comm)

    peak_p = _add_common(sub.add_parser("peak", help="Multi-GPU peak bandwidth measurement"))
    peak_p.set_defaults(func=cmd_peak)

    inf_p = _add_common(sub.add_parser("inference", help="Distributed inference scaling benchmark"))
    inf_p.add_argument("--model-path", required=True)
    inf_p.add_argument("--parallelism", choices=["tp", "pp"], default="tp")
    inf_p.add_argument("--preset", default="quick", choices=["quick", "standard"])
    inf_p.set_defaults(func=cmd_inference)

    args = p.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
