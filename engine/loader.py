"""
Unified checkpoint loader for any model in `reasoning_model.models`.

Reads `config.json` + `*.safetensors` from a HuggingFace checkpoint directory,
dispatches to the correct config + model class based on `config.json:model_type`,
and instantiates the model with weights loaded.

Usage:
    from reasoning_model.engine.loader import load_pretrained
    model = load_pretrained("/path/to/Qwen3.5-0.8B")
    # or:
    model = load_pretrained("/path/to/gemma-4-e2b-it")

Supported model_type values (auto-detected from config.json):
    "qwen3_5", "qwen3_5_text"   → reasoning_model.models.qwen3_5
    "gemma4", "gemma4_text"     → reasoning_model.models.gemma4

Pass `model_cls=` and/or `config=` explicitly to override the auto-detection.
"""

from __future__ import annotations

import json
from dataclasses import fields
from pathlib import Path
from typing import Any, Callable, Optional

import torch


# =====================================================================================
# Model registry (model_type → (text_config_cls, multi_config_cls or None,
#                                causal_lm_cls, conditional_gen_cls or None))
# =====================================================================================

def _registry() -> dict:
    """Lazy import to avoid circular deps + speed up `from engine.loader import ...`."""
    from reasoning_model.configs.qwen3_5 import Qwen3_5Config, Qwen3_5TextConfig, Qwen3_5VisionConfig
    from reasoning_model.models.qwen3_5 import Qwen3_5ForCausalLM, Qwen3_5ForConditionalGeneration

    reg: dict[str, dict[str, Any]] = {
        "qwen3_5": {
            "text_cfg": Qwen3_5TextConfig,
            "multi_cfg": Qwen3_5Config,
            "vision_cfg": Qwen3_5VisionConfig,
            "audio_cfg": None,
            "causal_lm": Qwen3_5ForCausalLM,
            "conditional_gen": Qwen3_5ForConditionalGeneration,
        },
        "qwen3_5_text": {  # alias
            "text_cfg": Qwen3_5TextConfig, "multi_cfg": Qwen3_5Config,
            "vision_cfg": Qwen3_5VisionConfig, "audio_cfg": None,
            "causal_lm": Qwen3_5ForCausalLM, "conditional_gen": Qwen3_5ForConditionalGeneration,
        },
    }
    # Gemma4 is optional — register only if importable
    try:
        from reasoning_model.configs.gemma4 import (
            Gemma4Config, Gemma4TextConfig, Gemma4VisionConfig, Gemma4AudioConfig,
        )
        from reasoning_model.models.gemma4 import Gemma4ForCausalLM, Gemma4ForConditionalGeneration
        reg["gemma4"] = {
            "text_cfg": Gemma4TextConfig, "multi_cfg": Gemma4Config,
            "vision_cfg": Gemma4VisionConfig, "audio_cfg": Gemma4AudioConfig,
            "causal_lm": Gemma4ForCausalLM, "conditional_gen": Gemma4ForConditionalGeneration,
        }
        reg["gemma4_text"] = reg["gemma4"]
    except ImportError:
        pass
    return reg


def _filter_kwargs(cls, d: dict) -> dict:
    accepted = {f.name for f in fields(cls)}
    return {k: v for k, v in d.items() if k in accepted}


# =====================================================================================
# Config + state-dict loading
# =====================================================================================

def load_config(model_dir: str | Path):
    """Read `config.json` and instantiate the right config object (text-only or multimodal)."""
    model_dir = Path(model_dir)
    raw = json.loads((model_dir / "config.json").read_text())

    model_type = raw.get("model_type", "qwen3_5")
    reg = _registry()
    if model_type not in reg:
        raise ValueError(
            f"Unknown model_type {model_type!r}. Known: {sorted(reg)}. "
            "Pass `config=...` explicitly to override."
        )
    spec = reg[model_type]
    multi_cfg_cls = spec["multi_cfg"]
    text_cfg_cls = spec["text_cfg"]
    vision_cfg_cls = spec["vision_cfg"]
    audio_cfg_cls = spec["audio_cfg"]

    is_multimodal = ("text_config" in raw) or ("vision_config" in raw) or ("audio_config" in raw)
    if is_multimodal:
        text_raw   = raw.get("text_config", {})
        vision_raw = raw.get("vision_config", {})
        audio_raw  = raw.get("audio_config", {})

        text_cfg   = text_cfg_cls(**_filter_kwargs(text_cfg_cls, text_raw))
        vision_cfg = vision_cfg_cls(**_filter_kwargs(vision_cfg_cls, vision_raw)) if (vision_cfg_cls and vision_raw) else None
        audio_cfg  = audio_cfg_cls (**_filter_kwargs(audio_cfg_cls,  audio_raw))  if (audio_cfg_cls  and audio_raw ) else None

        top_kwargs = _filter_kwargs(multi_cfg_cls, {
            k: v for k, v in raw.items()
            if k not in ("text_config", "vision_config", "audio_config", "architectures", "torch_dtype")
        })
        kwargs = dict(top_kwargs)
        kwargs["text_config"] = text_cfg
        if vision_cfg is not None: kwargs["vision_config"] = vision_cfg
        if audio_cfg  is not None: kwargs["audio_config"]  = audio_cfg
        return multi_cfg_cls(**kwargs)

    return text_cfg_cls(**_filter_kwargs(text_cfg_cls, raw))


def _gather_safetensors(model_dir: Path) -> dict[str, torch.Tensor]:
    """Concatenate every `*.safetensors` shard into one state_dict.

    Honors `model.safetensors.index.json`; otherwise globs both standard
    (`model-X-of-Y.safetensors`) and Qwen-style (`model.safetensors-X-of-Y.safetensors`).
    """
    from safetensors.torch import load_file

    index = model_dir / "model.safetensors.index.json"
    if index.exists():
        wmap = json.loads(index.read_text())["weight_map"]
        shards = sorted({model_dir / fname for fname in wmap.values()})
    else:
        shards = sorted(set(model_dir.glob("*.safetensors")) |
                        set(model_dir.glob("*.safetensors-*-of-*.safetensors")))
        if not shards and (model_dir / "pytorch_model.bin").exists():
            return torch.load(model_dir / "pytorch_model.bin", map_location="cpu", weights_only=True)

    state: dict[str, torch.Tensor] = {}
    for shard in shards:
        state.update(load_file(str(shard)))
    return state


def _default_remap(key: str) -> str:
    """Identity remap. Subclass / override if your checkpoint uses different names."""
    return key


# =====================================================================================
# Public API
# =====================================================================================

def load_pretrained(
    model_dir: str | Path,
    *,
    config: Optional[Any] = None,
    model_cls: Optional[type] = None,
    remap_fn: Callable[[str], str] = _default_remap,
    dtype: torch.dtype = torch.bfloat16,
    device: str | torch.device = "cuda",
    strict: bool = False,
):
    """Build a model from `config.json` + `*.safetensors` in `model_dir`.

    Args:
        model_dir: directory with `config.json` + `*.safetensors` (and optionally
                   `model.safetensors.index.json` for sharded checkpoints).
        config: optional pre-built config (overrides the one read from disk).
        model_cls: optional model class to instantiate. If None, inferred from
                   `config.model_type` and whether `text_config`/`vision_config` exists.
        remap_fn: callable str -> str to rewrite checkpoint keys before loading.
        dtype: cast weights to this dtype.
        device: where to place the model.
        strict: if True, raises on any missing/unexpected keys; otherwise warns.
    """
    model_dir = Path(model_dir)
    cfg = config if config is not None else load_config(model_dir)

    if model_cls is None:
        reg = _registry()
        # Find the right entry by class identity
        for spec in reg.values():
            if isinstance(cfg, spec["multi_cfg"]):
                model_cls = spec["conditional_gen"]
                break
            if isinstance(cfg, spec["text_cfg"]):
                model_cls = spec["causal_lm"]
                break
        if model_cls is None:
            raise ValueError(f"Could not infer model_cls from config of type {type(cfg).__name__}")

    model = model_cls(cfg).to(dtype=dtype, device=device)

    state = _gather_safetensors(model_dir)
    state = {remap_fn(k): v.to(dtype=dtype, device=device) for k, v in state.items()}

    # Handle tied word embeddings: if checkpoint stores embed_tokens but not lm_head,
    # alias them so load_state_dict doesn't warn.
    text_cfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
    if getattr(text_cfg, "tie_word_embeddings", False) and "lm_head.weight" not in state:
        for k in state:
            if "embed_tokens.weight" in k:
                state["lm_head.weight"] = state[k]
                break

    missing, unexpected = model.load_state_dict(state, strict=strict)

    # Honor the model's _keys_to_ignore_on_load_unexpected
    ignore_patterns = list(getattr(model, "_keys_to_ignore_on_load_unexpected", []) or [])
    if unexpected and ignore_patterns:
        import re
        unexpected = [k for k in unexpected
                      if not any(re.match(p, k) for p in ignore_patterns)]

    if strict and (missing or unexpected):
        raise RuntimeError(f"state_dict mismatch — missing={missing} unexpected={unexpected}")
    if missing:
        print(f"[loader] WARN: {len(missing)} missing keys; first 5: {missing[:5]}")
    if unexpected:
        print(f"[loader] WARN: {len(unexpected)} unexpected keys; first 5: {unexpected[:5]}")

    return model.eval()
