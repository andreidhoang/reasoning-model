"""
Benchmark variants for the real Gemma4 e2b checkpoint.

These variants load weights from ``$RM_GEMMA4_PATH`` (defaulting to
``/workspace/.hf_home/gemma-4-e2b-it``). Skipped at registration time when
the directory does not exist, so the suite stays portable.

Pair: ``gemma4-e2b-eager``  →  ``gemma4-e2b-compiled``

The variants exercise the model forward path that ``perf.benchmark`` measures
(prefill + DynamicCache decode). For a full StaticCache + power sweep, use
``cli/unified_report.py`` instead.
"""

from __future__ import annotations

import os
from pathlib import Path

import torch

from reasoning_model.bench.protocol import InferenceBenchmark, register_benchmark
from reasoning_model.perf import BenchmarkConfig


_DEFAULT_PATH = "/workspace/.hf_home/gemma-4-e2b-it"
_MODEL_PATH = os.environ.get("RM_GEMMA4_PATH", _DEFAULT_PATH)


def _quick_sweep() -> BenchmarkConfig:
    return BenchmarkConfig(
        prompt_lens=[128, 1024],
        gen_lens=[64],
        batch_sizes=[1],
        n_warmup=2,
        n_trials=3,
        device="cuda",
        dtype="bfloat16",
        print_pretty=False,
    )


def _load_model(compile_mode: str | None) -> torch.nn.Module:
    from reasoning_model.engine.optimized_inference import OptimizedGemma4InferenceEngine

    engine = OptimizedGemma4InferenceEngine.from_pretrained(
        _MODEL_PATH,
        device="cuda",
        dtype=torch.bfloat16,
        compile_mode=compile_mode,
        max_cache_len=4096,
    )
    return engine.model


if Path(_MODEL_PATH).is_dir():

    @register_benchmark(name="gemma4-e2b-eager", baseline=None)
    class Gemma4E2bEager(InferenceBenchmark):
        """Real Gemma4 e2b checkpoint, eager forward."""

        def setup(self) -> torch.nn.Module:
            return _load_model(compile_mode=None)

        def get_sweep_config(self) -> BenchmarkConfig:
            return _quick_sweep()

    @register_benchmark(name="gemma4-e2b-compiled", baseline="gemma4-e2b-eager")
    class Gemma4E2bCompiled(InferenceBenchmark):
        """Real Gemma4 e2b checkpoint, torch.compile(mode='default')."""

        def setup(self) -> torch.nn.Module:
            return _load_model(compile_mode="default")

        def get_sweep_config(self) -> BenchmarkConfig:
            cfg = _quick_sweep()
            cfg.n_warmup = 3  # extra warmup for compile
            return cfg
