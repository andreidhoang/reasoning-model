"""
Built-in benchmark variants available out of the box.

These serve as smoke-test benchmarks so the suite runs even without a custom
registry directory.
"""

from __future__ import annotations

import torch

from reasoning_model.bench.protocol import InferenceBenchmark, register_benchmark
from reasoning_model.perf import BenchmarkConfig


# =====================================================================================
# Gemma4 variants
# =====================================================================================

def _gemma4_tiny_config():
    from reasoning_model.models import gemma4 as g
    return g.Gemma4TextConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        global_head_dim=16,
        max_position_embeddings=512,
        layer_types=["full_attention", "full_attention"],
        rope_parameters={"full_attention": {"rope_type": "default", "rope_theta": 10000.0}},
        hidden_size_per_layer_input=0,
        pad_token_id=0,
        eos_token_id=1,
        bos_token_id=2,
    )


def _gemma4_sweep_config() -> BenchmarkConfig:
    return BenchmarkConfig(
        prompt_lens=[128],
        gen_lens=[64],
        batch_sizes=[1],
        n_warmup=1,
        n_trials=3,
        device="cuda" if torch.cuda.is_available() else "cpu",
        dtype="bfloat16",
        print_pretty=False,
    )


@register_benchmark(name="gemma4-eager", baseline=None)
class Gemma4Eager(InferenceBenchmark):
    def setup(self) -> torch.nn.Module:
        from reasoning_model.models import gemma4 as g
        cfg = _gemma4_tiny_config()
        return g.Gemma4ForCausalLM(cfg).to(dtype=torch.bfloat16, device="cuda").eval()

    def get_sweep_config(self) -> BenchmarkConfig:
        return _gemma4_sweep_config()


@register_benchmark(name="gemma4-compiled", baseline="gemma4-eager")
class Gemma4Compiled(InferenceBenchmark):
    def setup(self) -> torch.nn.Module:
        model = Gemma4Eager().setup()
        return torch.compile(model, mode="default", fullgraph=False)

    def get_sweep_config(self) -> BenchmarkConfig:
        return _gemma4_sweep_config()
