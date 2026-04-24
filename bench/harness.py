"""
BenchmarkHarness — production-grade benchmark execution.

Features:
- Subprocess isolation (fresh Python interpreter per variant)
- Timeout protection with SIGTERM → SIGKILL escalation
- Profiling integration (PyTorch Profiler, Nsight Systems, Nsight Compute)
- Graceful degradation when profilers are unavailable
- JSON IPC over stdin/stdout

Usage::

    from reasoning_model.bench.harness import BenchmarkHarness, HarnessConfig
    from reasoning_model.bench.protocol import InferenceBenchmark

    harness = BenchmarkHarness(HarnessConfig())
    result = harness.run(benchmark_instance)
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path
from typing import Optional

from reasoning_model.bench.protocol import (
    BenchmarkResult,
    HarnessConfig,
    InferenceBenchmark,
    ProfilingConfig,
)


# =====================================================================================
# Profiler availability
# =====================================================================================

def _nsys_available() -> bool:
    return shutil.which("nsys") is not None


def _ncu_available() -> bool:
    return shutil.which("ncu") is not None


# =====================================================================================
# Timeout helpers
# =====================================================================================

def _killpg(pid: int, sig: int) -> None:
    try:
        os.killpg(pid, sig)
    except ProcessLookupError:
        pass


def _terminate_process_group(proc: subprocess.Popen, grace_period_s: float = 5.0) -> None:
    """Send SIGTERM, wait, then SIGKILL to the whole process group."""
    try:
        _killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=grace_period_s)
    except subprocess.TimeoutExpired:
        _killpg(proc.pid, signal.SIGKILL)
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            pass


# =====================================================================================
# Command builder
# =====================================================================================

def _build_command(job: dict, profiling: ProfilingConfig, fast: bool) -> list[str]:
    """Build the subprocess command list, optionally prefixing with profilers."""
    python = sys.executable
    runner_module = "reasoning_model.bench.runner"

    cmd = [python, "-m", runner_module]

    # Determine which profiler to wrap with (only one at a time to avoid conflicts)
    # Priority: nsys > ncu > plain (PyTorch profiler is handled inside runner)
    use_nsys = profiling.nsight_systems and _nsys_available() and not fast
    use_ncu = profiling.nsight_compute and _ncu_available() and not fast and not use_nsys

    out_dir = Path(profiling.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    variant = job.get("variant_name", "unknown")
    timestamp = time.strftime("%Y%m%d_%H%M%S")

    if use_nsys:
        nsys_out = out_dir / f"{variant}_{timestamp}.nsys-rep"
        # nsys profile writes to the given output path
        cmd = [
            "nsys", "profile",
            "-t", "cuda,nvtx,osrt,cublas,cudnn",
            "--python-sampling=true",
            "--cudabacktrace=true",
            "-o", str(nsys_out.with_suffix("")),  # nsys adds .nsys-rep
        ] + cmd
        job["_profiler"] = "nsys"
        job["_profiler_out"] = str(nsys_out)

    elif use_ncu:
        ncu_out = out_dir / f"{variant}_{timestamp}.ncu-rep"
        cmd = [
            "ncu",
            "--target-action", "none",
            "--kernel-name", "regex:.*",
            "--metrics", "gpu__time_duration.avg,sm__throughput.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active",
            "--export", str(ncu_out.with_suffix("")),  # ncu adds .ncu-rep
        ] + cmd
        job["_profiler"] = "ncu"
        job["_profiler_out"] = str(ncu_out)

    return cmd


def _resolve_timeout(job: dict, harness_config: HarnessConfig) -> int:
    """Pick the right timeout based on whether we're wrapped by a profiler."""
    profiler = job.get("_profiler")
    if profiler == "nsys":
        return harness_config.nsys_timeout_s
    if profiler == "ncu":
        return harness_config.ncu_timeout_s
    return harness_config.benchmark_timeout_s


# =====================================================================================
# Harness
# =====================================================================================

class BenchmarkHarness:
    """Run ``InferenceBenchmark`` variants in isolated subprocesses."""

    def __init__(self, config: HarnessConfig):
        self.config = config

    def run(self, benchmark: InferenceBenchmark) -> BenchmarkResult:
        """Execute a single benchmark variant and return the result."""
        job = benchmark.to_runner_dict()
        job["harness_config"] = {
            "n_warmup": self.config.n_warmup,
            "n_trials": self.config.n_trials,
            "fast": self.config.fast,
            "profiling": {
                "pytorch_profiler": self.config.profiling.pytorch_profiler,
                "nsight_systems": self.config.profiling.nsight_systems,
                "nsight_compute": self.config.profiling.nsight_compute,
                "output_dir": self.config.profiling.output_dir,
            },
        }

        cmd = _build_command(job, self.config.profiling, self.config.fast)
        timeout = _resolve_timeout(job, self.config)

        start = time.perf_counter()
        proc: subprocess.Popen | None = None
        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                preexec_fn=os.setsid,  # new process group for reliable group kill
            )
            stdout_data, stderr_data = proc.communicate(
                input=json.dumps(job),
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            if proc is not None:
                _terminate_process_group(proc)
                # Try to grab whatever was emitted before death
                try:
                    stdout_data, stderr_data = proc.communicate(timeout=5.0)
                except Exception:
                    stdout_data, stderr_data = "", ""
            elapsed = time.perf_counter() - start
            return BenchmarkResult(
                variant_name=benchmark.name,
                success=False,
                error_message=f"Timeout after {timeout}s",
                traceback_str=stderr_data[-2000:] if stderr_data else None,
                profiling_outputs={},
                elapsed_wall_s=round(elapsed, 3),
            )
        except Exception as e:
            elapsed = time.perf_counter() - start
            if proc is not None and proc.poll() is None:
                _terminate_process_group(proc)
            return BenchmarkResult(
                variant_name=benchmark.name,
                success=False,
                error_message=f"Subprocess spawn failed: {type(e).__name__}: {e}",
                traceback_str=traceback.format_exc(),
                profiling_outputs={},
                elapsed_wall_s=round(elapsed, 3),
            )

        elapsed = time.perf_counter() - start

        # Parse JSON from stdout (may have profiler noise lines; grab the last JSON-looking line)
        result_dict = _extract_json(stdout_data)
        if result_dict is None:
            return BenchmarkResult(
                variant_name=benchmark.name,
                success=False,
                error_message="Could not parse runner JSON output",
                traceback_str=f"stdout:\n{stdout_data[-2000:]}\n\nstderr:\n{stderr_data[-2000:]}",
                profiling_outputs={},
                elapsed_wall_s=round(elapsed, 3),
            )

        result = BenchmarkResult.from_dict(result_dict)
        # Enrich with any profiler output paths discovered from the job dict
        if job.get("_profiler_out"):
            prof_key = job.get("_profiler", "external")
            result.profiling_outputs[prof_key] = job["_profiler_out"]

        # Ensure elapsed reflects wall clock including profiling overhead
        result.elapsed_wall_s = round(elapsed, 3)
        return result


def _extract_json(stdout_data: str) -> Optional[dict]:
    """Try to find a JSON object in stdout. Tries the whole string, then each line."""
    text = stdout_data.strip()
    if not text:
        return None
    # Try whole thing first
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # Try last non-empty line (runner prints JSON as final line)
    for line in reversed(text.splitlines()):
        line = line.strip()
        if not line:
            continue
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            continue
    # Try to find any line that starts with {
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue
    return None


# =====================================================================================
# Convenience: run a suite
# =====================================================================================

def run_suite(benchmarks: list[InferenceBenchmark],
              config: HarnessConfig) -> list[BenchmarkResult]:
    """Run a list of benchmarks sequentially with the same harness config.

    Returns results in the same order. Stops on the first fatal error only if
    the benchmark itself raises inside the subprocess (which is already caught).
    """
    harness = BenchmarkHarness(config)
    results: list[BenchmarkResult] = []
    for bm in benchmarks:
        print(f"[harness] Running {bm.name} ...", flush=True)
        result = harness.run(bm)
        status = "PASS" if result.success else "FAIL"
        print(f"[harness] {bm.name}: {status} in {result.elapsed_wall_s:.1f}s", flush=True)
        if not result.success:
            print(f"[harness]   → {result.error_message}", flush=True)
        results.append(result)
    return results
