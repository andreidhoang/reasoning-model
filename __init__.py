"""
reasoning_model — educational from-scratch PyTorch implementations of
Qwen3.5 and Gemma4 with no runtime dependency on the `transformers` package.
Built to be read, modified, and learned from.

Public API — typical usage:

    # 1. Load a real checkpoint
    from reasoning_model import load_pretrained
    model = load_pretrained("/path/to/Qwen3.5-0.8B")

    # 2. Generate text
    from reasoning_model import generate, chat
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file("/path/to/Qwen3.5-0.8B/tokenizer.json")
    out = chat(model, tok, [{"role": "user", "content": "Hi"}], max_new_tokens=128)

    # 3. Build a model from a named preset (no checkpoint needed)
    from reasoning_model import qwen35_0p8b
    from reasoning_model.models.qwen3_5 import Qwen3_5ForCausalLM
    cfg = qwen35_0p8b()
    model = Qwen3_5ForCausalLM(cfg)

    # 4. Benchmark
    from reasoning_model import benchmark, BenchmarkConfig
    benchmark(model, config=BenchmarkConfig(prompt_lens=[128], gen_lens=[64], batch_sizes=[1]))

Package layout:

    reasoning_model/
    ├── compat/     transformers shims (PreTrainedModel, Cache, ROPE, ACT2FN, ...)
    ├── models/     model architectures (qwen3_5.py, gemma4.py)
    ├── configs/    config dataclasses + named preset factories
    ├── engine/     inference primitives — generate, chat, load_pretrained, ChatML
    │               + class-based Gemma4InferenceEngine for batched/RL use cases
    ├── perf.py     benchmarking + profiling (TTFT, TPOT, MFU, MBU, output health)
    ├── cli/        command-line entry points — chat (REPL), infer (one-shot), bench, compare
    └── tests/
"""

# Engine — inference primitives
from reasoning_model.engine import (
    Gemma4InferenceEngine,
    OptimizedGemma4InferenceEngine,
    Qwen3_5InferenceEngine,
    chat,
    format_chatml,
    generate,
    load_config,
    load_pretrained,
)

# Configs — preset factories
from reasoning_model.configs import (
    Qwen3_5Config,
    Qwen3_5TextConfig,
    Qwen3_5VisionConfig,
    qwen35_0p8b,
    qwen35_9b,
    qwen35_a3_35b_moe,
    qwen35_vl_a3_35b,
)

# Perf — benchmarking
from reasoning_model.perf import (
    BenchmarkConfig,
    BenchmarkReport,
    PRESETS as BENCH_PRESETS,
    TrialResult,
    benchmark,
)


__all__ = [
    # Inference
    "load_pretrained", "load_config",
    "generate", "chat", "format_chatml",
    "Qwen3_5InferenceEngine", "Gemma4InferenceEngine", "OptimizedGemma4InferenceEngine",
    # Configs
    "Qwen3_5Config", "Qwen3_5TextConfig", "Qwen3_5VisionConfig",
    "qwen35_0p8b", "qwen35_9b", "qwen35_a3_35b_moe", "qwen35_vl_a3_35b",
    # Perf
    "benchmark", "BenchmarkConfig", "BenchmarkReport", "TrialResult", "BENCH_PRESETS",
]
