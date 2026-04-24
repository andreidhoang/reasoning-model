"""
Subprocess benchmark runner.

Reads a JSON job description from **stdin**, executes the benchmark, and writes
a JSON ``BenchmarkResult`` to **stdout**.

This module is intentionally kept small and free of top-level heavy imports
(so import latency does not bloat the harness timeout).

Usage (normally called by ``BenchmarkHarness``, not manually)::

    echo '{"module":"...","class":"...",...}' | python -m reasoning_model.bench.runner
"""

from __future__ import annotations

import importlib
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Optional

# We import torch lazily inside main() so that merely importing this module
# does not initialize CUDA (which would prevent forking in some contexts).


def _import_benchmark(module_path: str, class_name: str, registry_key: Optional[str] = None):
    """Dynamically import and instantiate the benchmark class."""
    if registry_key:
        from reasoning_model.bench.protocol import get_registry
        reg = get_registry()
        if registry_key in reg:
            return reg[registry_key]()
    mod = importlib.import_module(module_path)
    cls = getattr(mod, class_name)
    return cls()


def _run_with_pytorch_profiler(model, benchmark, config, out_dir: Path) -> tuple[Any, str]:
    """Wrap perf.benchmark() with PyTorch profiler and return (report, trace_path)."""
    import torch.profiler
    from reasoning_model.perf import benchmark as perf_benchmark

    trace_file = out_dir / f"{benchmark.name}_torch_trace.json"
    trace_file.parent.mkdir(parents=True, exist_ok=True)

    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ],
        record_shapes=False,
        profile_memory=False,
        with_stack=False,
    ) as prof:
        report = perf_benchmark(model, config=config)

    prof.export_chrome_trace(str(trace_file))
    return report, str(trace_file)


def _run_plain(model, benchmark, config) -> Any:
    """Run perf.benchmark() without extra profilers."""
    from reasoning_model.perf import benchmark as perf_benchmark
    return perf_benchmark(model, config=config)


def main() -> int:
    # Read job from stdin
    try:
        raw = sys.stdin.read()
        job = json.loads(raw)
    except Exception as e:
        result = {
            "variant_name": "unknown",
            "success": False,
            "error_message": f"Failed to parse stdin JSON: {e}",
            "traceback_str": traceback.format_exc(),
            "profiling_outputs": {},
            "elapsed_wall_s": 0.0,
        }
        print(json.dumps(result))
        return 1

    variant_name = job.get("variant_name", "unknown")
    module_path = job.get("module", "")
    class_name = job.get("class", "")
    harness_config = job.get("harness_config", {})
    profiling_cfg = harness_config.get("profiling", {})
    fast = harness_config.get("fast", False)

    t0 = time.perf_counter()
    profiling_outputs: dict[str, str] = {}
    report: Any = None
    error_message: str | None = None
    traceback_str: str | None = None

    try:
        import torch

        # Auto-detect GPU architecture and apply safe PyTorch/Inductor/Triton
        # settings once per subprocess (fresh interpreter).
        # We intentionally skip CUDA graph configuration here because not all
        # benchmark models are compatible with cudagraph_trees; the benchmark
        # author can enable graphs explicitly in setup() if desired.
        try:
            from reasoning_model.bench.hw_config import detect_gpu, configure_pytorch
            gpu = detect_gpu()
            if gpu.device_id >= 0:
                configure_pytorch(gpu, verbose=False, enable_cudagraphs=False)
        except Exception:
            pass

        benchmark = _import_benchmark(module_path, class_name, job.get("registry_key"))
        sweep_config = benchmark.get_sweep_config()

        # Harness is the single source of truth for n_warmup / n_trials.
        # Fast mode is already baked into the harness values it sends.
        if harness_config.get("n_warmup") is not None:
            sweep_config.n_warmup = harness_config["n_warmup"]
        if harness_config.get("n_trials") is not None:
            sweep_config.n_trials = harness_config["n_trials"]

        # Ensure output dir exists for any profiling artifacts
        out_dir = Path(profiling_cfg.get("output_dir", "bench/profiles"))
        out_dir.mkdir(parents=True, exist_ok=True)

        # Build model once
        model = benchmark.setup()

        # PyTorch profiler (only if not fast mode and enabled)
        use_pt_prof = (
            profiling_cfg.get("pytorch_profiler", True)
            and not fast
        )

        if use_pt_prof:
            report = _run_with_pytorch_profiler(model, benchmark, sweep_config, out_dir)
            profiling_outputs["pytorch_profiler"] = report[1]
            report = report[0]
        else:
            report = _run_plain(model, benchmark, sweep_config)

        # Validate
        report_dict = report if isinstance(report, dict) else _report_to_dict(report)
        validation_err = benchmark.validate_result(report_dict)
        if validation_err:
            error_message = validation_err

        # Teardown
        try:
            benchmark.teardown(model)
        except Exception as e:
            # Teardown errors are non-fatal but logged
            if error_message is None:
                error_message = f"Teardown error: {e}"

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Serialize report to dict if needed
        if not isinstance(report, dict):
            report = _report_to_dict(report)

    except Exception as e:
        error_message = f"{type(e).__name__}: {e}"
        traceback_str = traceback.format_exc()
        # Attempt CUDA reset so the parent sees a cleaner state
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
        except Exception:
            pass

    elapsed = time.perf_counter() - t0

    result = {
        "variant_name": variant_name,
        "success": error_message is None and report is not None,
        "report": report,
        "error_message": error_message,
        "traceback_str": traceback_str,
        "profiling_outputs": profiling_outputs,
        "elapsed_wall_s": round(elapsed, 3),
    }
    print(json.dumps(result))
    return 0 if result["success"] else 1


def _report_to_dict(report) -> dict:
    """Best-effort convert a BenchmarkReport dataclass to dict."""
    from dataclasses import asdict
    if hasattr(report, "__dataclass_fields__"):
        return asdict(report)
    # Fallback: try to dict-ify known attributes
    d = {}
    for attr in ["model_name", "n_params", "dtype", "device", "gpu_name",
                 "gpu_peak_tflops", "gpu_peak_bandwidth_gb_s", "config",
                 "trials", "power"]:
        if hasattr(report, attr):
            d[attr] = getattr(report, attr)
    return d


if __name__ == "__main__":
    sys.exit(main())
