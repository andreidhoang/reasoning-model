"""
Benchmark variants for Qwen3.5 0.8B.

This registry module defines baseline/optimized pairs specifically for the
0.8B dense variant, targeting the hybrid linear/full attention architecture.
"""

from __future__ import annotations

import torch

from reasoning_model.bench.protocol import InferenceBenchmark, register_benchmark
from reasoning_model.perf import BenchmarkConfig


def _build_model(compile_mode: str | None = None):
    from reasoning_model.configs import qwen35_0p8b
    from reasoning_model.models.qwen3_5 import Qwen3_5ForCausalLM
    cfg = qwen35_0p8b()
    model = Qwen3_5ForCausalLM(cfg).to(dtype=torch.bfloat16, device="cuda").eval()
    if compile_mode is not None:
        torch._dynamo.config.recompile_limit = 64
        model = torch.compile(model, mode=compile_mode, fullgraph=False)
    return model


def _standard_sweep() -> BenchmarkConfig:
    return BenchmarkConfig(
        prompt_lens=[128, 1024, 4096],
        gen_lens=[64, 256],
        batch_sizes=[1],
        n_warmup=2,
        n_trials=5,
        device="cuda",
        dtype="bfloat16",
        print_pretty=False,
    )


def _quick_sweep() -> BenchmarkConfig:
    return BenchmarkConfig(
        prompt_lens=[128, 1024],
        gen_lens=[64],
        batch_sizes=[1],
        n_warmup=1,
        n_trials=3,
        device="cuda",
        dtype="bfloat16",
        print_pretty=False,
    )


# =====================================================================================
# Baseline / Optimized pairs
# =====================================================================================

@register_benchmark(name="qwen35-0p8b-eager", baseline=None)
class Qwen35_0p8b_Eager(InferenceBenchmark):
    """Eager baseline with DynamicCache."""

    def setup(self) -> torch.nn.Module:
        return _build_model(compile_mode=None)

    def get_sweep_config(self) -> BenchmarkConfig:
        return _quick_sweep()


@register_benchmark(name="qwen35-0p8b-compiled-default", baseline="qwen35-0p8b-eager")
class Qwen35_0p8b_CompiledDefault(InferenceBenchmark):
    """torch.compile(mode='default') — Triton kernel fusion."""

    def setup(self) -> torch.nn.Module:
        return _build_model(compile_mode="default")

    def get_sweep_config(self) -> BenchmarkConfig:
        cfg = _quick_sweep()
        cfg.n_warmup = 3  # extra warmup for compile
        return cfg


@register_benchmark(name="qwen35-0p8b-compiled-reduce", baseline="qwen35-0p8b-eager")
class Qwen35_0p8b_CompiledReduce(InferenceBenchmark):
    """torch.compile(mode='reduce-overhead') — CUDA graphs."""

    def setup(self) -> torch.nn.Module:
        return _build_model(compile_mode="reduce-overhead")

    def get_sweep_config(self) -> BenchmarkConfig:
        cfg = _quick_sweep()
        cfg.n_warmup = 3
        return cfg
