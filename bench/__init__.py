"""
Production benchmarking subsystem for reasoning_model.

Provides:
- ``InferenceBenchmark`` protocol for defining benchmark variants
- ``BenchmarkHarness`` with subprocess isolation, timeouts, and profiling
- ``discover_pairs()`` for auto-discovering baseline/optimized pairs
- ``compare_results()`` for computing speedups
- ``measure_peaks()`` for dynamic hardware baseline measurement
- ``DistributedHarness`` for multi-GPU communication and inference benchmarks

Quick start::

    from reasoning_model.bench import InferenceBenchmark, BenchmarkHarness, discover_pairs
"""

from reasoning_model.bench.protocol import (
    BenchmarkResult,
    HarnessConfig,
    InferenceBenchmark,
    ProfilingConfig,
    register_benchmark,
)
from reasoning_model.bench.harness import BenchmarkHarness, run_suite
from reasoning_model.bench.discovery import discover_pairs, list_variants
from reasoning_model.bench.compare import compare_results, VariantComparison
from reasoning_model.bench.peak import measure_peaks, peak_for_utilization
from reasoning_model.bench.dist_harness import DistributedHarness, DistBenchmarkConfig

__all__ = [
    "BenchmarkResult",
    "HarnessConfig",
    "InferenceBenchmark",
    "ProfilingConfig",
    "register_benchmark",
    "BenchmarkHarness",
    "run_suite",
    "discover_pairs",
    "list_variants",
    "compare_results",
    "VariantComparison",
    "measure_peaks",
    "peak_for_utilization",
    "DistributedHarness",
    "DistBenchmarkConfig",
]
