"""
Inference engine — model loading, autoregressive generation, ChatML formatting.

Two flavors of inference:

  Functional (lightweight, model-agnostic):
      from reasoning_model.engine import generate, chat, load_pretrained
      model = load_pretrained("/path/to/Qwen3.5-0.8B")
      out_ids = generate(model, input_ids, max_new_tokens=128)

  Class-based (batched + log-probs for RL):
      from reasoning_model.engine import Gemma4InferenceEngine, Qwen3_5InferenceEngine
      engine = Gemma4InferenceEngine.from_pretrained(...)
      out = engine.generate(["prompt"], max_new_tokens=128)

  Optimized Gemma4 (StaticCache + torch.compile):
      from reasoning_model.engine import OptimizedGemma4InferenceEngine
"""

from reasoning_model.engine.chatml import format_chatml
from reasoning_model.engine.generate import chat, generate
from reasoning_model.engine.inference_engine import (
    Gemma4InferenceEngine,
    InferenceEngine,
    Qwen3_5InferenceEngine,
)
from reasoning_model.engine.loader import load_config, load_pretrained
from reasoning_model.engine.optimized_inference import OptimizedGemma4InferenceEngine

__all__ = [
    # Functional API (works for any LM in this repo)
    "chat",
    "generate",
    "format_chatml",
    "load_config",
    "load_pretrained",
    # Class-based engines
    "InferenceEngine",
    "Qwen3_5InferenceEngine",
    "Gemma4InferenceEngine",
    "OptimizedGemma4InferenceEngine",
]
