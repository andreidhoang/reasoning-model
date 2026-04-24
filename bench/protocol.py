"""
Benchmark Protocol for reasoning_model inference benchmarking.

Every discoverable benchmark must subclass ``InferenceBenchmark`` and implement
``setup()``, ``get_sweep_config()``, and ``teardown()``.

The harness (``bench.harness``) calls these methods inside a subprocess,
collects the JSON report, and optionally wraps execution with profilers.
"""

from __future__ import annotations

import abc
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import torch

from reasoning_model.perf import BenchmarkConfig


# =====================================================================================
# Benchmark result envelope (what the harness expects back from the subprocess)
# =====================================================================================

@dataclass
class BenchmarkResult:
    """Result of a single benchmark variant execution."""

    variant_name: str
    success: bool
    report: Optional[dict] = None          # raw BenchmarkReport dict from perf.benchmark
    error_message: Optional[str] = None
    traceback_str: Optional[str] = None
    profiling_outputs: dict[str, str] = field(default_factory=dict)  # profiler -> file path
    elapsed_wall_s: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "BenchmarkResult":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


# =====================================================================================
# Profiling configuration
# =====================================================================================

@dataclass
class ProfilingConfig:
    """Which profilers to enable. All default to True (graceful degradation if missing)."""

    pytorch_profiler: bool = True
    nsight_systems: bool = True
    nsight_compute: bool = True
    output_dir: str = "bench/profiles"


# =====================================================================================
# Harness configuration
# =====================================================================================

@dataclass
class HarnessConfig:
    """Top-level configuration passed to BenchmarkHarness."""

    # Timing
    benchmark_timeout_s: int = 120
    nsys_timeout_s: int = 300
    ncu_timeout_s: int = 600
    suite_timeout_s: int = 14400

    # Statistical rigor
    n_warmup: int = 2
    n_trials: int = 5

    # Profiling
    profiling: ProfilingConfig = field(default_factory=ProfilingConfig)

    # Reporting
    output_json_path: Optional[str] = None
    output_md_path: Optional[str] = None

    # Fast mode (for CI / quick validation)
    fast: bool = False

    def with_fast_mode(self) -> "HarnessConfig":
        """Return a copy with reduced iterations for quick smoke tests."""
        return HarnessConfig(
            benchmark_timeout_s=self.benchmark_timeout_s,
            nsys_timeout_s=self.nsys_timeout_s,
            ncu_timeout_s=self.ncu_timeout_s,
            suite_timeout_s=self.suite_timeout_s,
            n_warmup=1,
            n_trials=3,
            profiling=ProfilingConfig(
                pytorch_profiler=False,
                nsight_systems=False,
                nsight_compute=False,
                output_dir=self.profiling.output_dir,
            ),
            output_json_path=self.output_json_path,
            output_md_path=self.output_md_path,
            fast=True,
        )


# =====================================================================================
# Benchmark Protocol (ABC)
# =====================================================================================

class InferenceBenchmark(abc.ABC):
    """Protocol that every benchmark variant must implement.

    The lifecycle inside the subprocess runner is:

        benchmark = cls()
        model = benchmark.setup()
        config = benchmark.get_sweep_config()
        report = perf.benchmark(model, config=config)
        benchmark.teardown(model)
    """

    # Override in subclass
    name: str = ""
    baseline: Optional[str] = None   # if set, this variant is an optimization of `baseline`

    @abc.abstractmethod
    def setup(self) -> torch.nn.Module:
        """Build and return the model/engine to benchmark.

        Must not call ``perf.benchmark()`` — that is the runner's job.
        """
        ...

    def get_sweep_config(self) -> BenchmarkConfig:
        """Return the inner sweep configuration.

        Defaults to a minimal smoke test. Override for heavier sweeps.
        """
        return BenchmarkConfig(
            prompt_lens=[128],
            gen_lens=[64],
            batch_sizes=[1],
            n_warmup=2,
            n_trials=5,
            device="cuda" if torch.cuda.is_available() else "cpu",
            dtype="bfloat16",
            output_json_path=None,
            print_pretty=False,
        )

    def teardown(self, model: torch.nn.Module) -> None:
        """Cleanup. Default implementation deletes the model and empties CUDA cache."""
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

    def validate_result(self, report: dict) -> Optional[str]:
        """Validate a successful report. Return an error string or None if valid."""
        trials = report.get("trials", [])
        if not trials:
            return "No trials in report"
        for t in trials:
            if t.get("nan_rate", 0) > 0.05:
                return f"High NaN rate ({t['nan_rate']:.2%}) in cell L_p={t['prompt_len']} L_g={t['gen_len']} B={t['batch_size']}"
        return None

    def to_runner_dict(self) -> dict:
        """Serialize enough metadata so the subprocess can reconstruct and run this benchmark."""
        registry_key = None
        for k, cls in _REGISTRY.items():
            if cls is self.__class__:
                registry_key = k
                break
        return {
            "variant_name": self.name,
            "module": self.__class__.__module__,
            "class": self.__class__.__qualname__,
            "registry_key": registry_key,
        }


# =====================================================================================
# Registry helpers
# =====================================================================================

_REGISTRY: dict[str, type[InferenceBenchmark]] = {}


def register_benchmark(name: str, baseline: Optional[str] = None):
    """Class decorator that registers a benchmark variant.

    Example::

        @register_benchmark(name="gemma4-eager", baseline=None)
        class Gemma4Eager(InferenceBenchmark):
            ...

        @register_benchmark(name="gemma4-compiled", baseline="gemma4-eager")
        class Gemma4Compiled(InferenceBenchmark):
            ...
    """
    def decorator(cls: type[InferenceBenchmark]) -> type[InferenceBenchmark]:
        cls.name = name
        cls.baseline = baseline
        _REGISTRY[name] = cls
        return cls
    return decorator


def get_registry() -> dict[str, type[InferenceBenchmark]]:
    return dict(_REGISTRY)


def clear_registry() -> None:
    _REGISTRY.clear()
