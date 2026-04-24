"""
hf_compat.py — inlined replacements for the transformers symbols used by qwen3_5.py.

This file removes the dependency on `transformers` for everything except CUDA kernels
(causal_conv1d, fla, flash-attn). It is NOT a general-purpose HF compatibility layer:
no `from_pretrained`, no `.generate()`, no AutoModel/AutoConfig. The caller is expected
to load weights with `state_dict` and write their own decoding loop.

Sections:
    A) Typing stubs                  - Unpack, TransformersKwargs, FlashAttentionKwargs
    B) Logging                       - thin wrapper over stdlib logging
    C) Configs                       - Qwen3_5{Text,Vision,}Config dataclasses
    D) Output dataclasses            - ModelOutput, BaseModelOutputWithPast, ...
    E) Activations                   - ACT2FN
    F) init namespace                - init.ones_, init.copy_, init.zeros_
    G) Cache                         - Cache, DynamicLayer, LinearAttentionLayer, DynamicCache
    H) RoPE                          - ROPE_INIT_FUNCTIONS + dynamic_rope_update
    I) Causal mask                   - create_causal_mask
    J) Attention dispatch            - eager/sdpa + ALL_ATTENTION_FUNCTIONS
    K) Utility helpers               - is_*, maybe_autocast
    L) Decorators                    - auto_docstring, can_return_tuple, merge_with_config_defaults, ...
    M) Base classes                  - PreTrainedModel, GenerationMixin, GradientCheckpointingLayer
"""

from __future__ import annotations

import functools
import logging as _stdlogging
import math
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field, fields
from functools import partial
from typing import Any, Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# =====================================================================================
# Section A — Typing stubs (replace transformers' Unpack / TransformersKwargs / FlashAttentionKwargs)
# =====================================================================================
# `Unpack[X]` in type hints is purely documentary at runtime. We expose a class with
# `__class_getitem__` so `Unpack[FlashAttentionKwargs]` works at module-import time.

class _UnpackMeta(type):
    def __getitem__(cls, item):
        return item

class Unpack(metaclass=_UnpackMeta):
    pass

TransformersKwargs = dict
FlashAttentionKwargs = dict


# =====================================================================================
# Section B — Logging
# =====================================================================================

class _Logger:
    """stdlib Logger plus `warning_once` (transformers' Logger adds this method)."""

    def __init__(self, inner: _stdlogging.Logger):
        self._inner = inner
        self._warned: set = set()

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def warning_once(self, msg, *args, **kwargs):
        if msg in self._warned:
            return
        self._warned.add(msg)
        self._inner.warning(msg, *args, **kwargs)


class _LoggerNS:
    @staticmethod
    def get_logger(name: str):
        return _Logger(_stdlogging.getLogger(name))

logging = _LoggerNS()


# =====================================================================================
# Section C — Configs (re-exported from reasoning_model.configs.qwen3_5)
# =====================================================================================
# The config dataclasses live in their own file so that adding a new model variant or
# tweaking a field doesn't require touching this compatibility-shim file. We re-export
# the names here only for backwards compatibility with the existing
# `from hf_compat import Qwen3_5*Config` import in models/qwen3_5.py.

from reasoning_model.configs.qwen3_5 import (  # noqa: E402  (intentional re-export)
    _ConfigBase,
    Qwen3_5Config,
    Qwen3_5TextConfig,
    Qwen3_5VisionConfig,
)


# =====================================================================================
# Section D — Output dataclasses
# =====================================================================================

@dataclass
class ModelOutput:
    """Tiny replacement for transformers.utils.ModelOutput.

    Mimics enough of the upstream class to support both attribute access
    (`outputs.last_hidden_state`), dict-style access (`outputs["last_hidden_state"]`),
    `**outputs` mapping-unpacking (only the not-None fields), and `.to_tuple()` for the
    `return_dict=False` legacy path.
    """

    def __getitem__(self, key):
        if isinstance(key, str):
            return getattr(self, key)
        return self.to_tuple()[key]

    def __setitem__(self, key, value):
        setattr(self, key, value)

    def __contains__(self, key):
        return hasattr(self, key) and getattr(self, key) is not None

    def keys(self):
        # Only emit keys whose value is not None — matches HF behaviour for **unpacking.
        return [f.name for f in fields(self) if getattr(self, f.name) is not None]

    def values(self):
        return [getattr(self, k) for k in self.keys()]

    def items(self):
        return [(k, getattr(self, k)) for k in self.keys()]

    def __iter__(self):
        return iter(self.keys())

    def to_tuple(self):
        return tuple(getattr(self, f.name) for f in fields(self) if getattr(self, f.name) is not None)


@dataclass
class BaseModelOutputWithPast(ModelOutput):
    last_hidden_state: Optional[torch.FloatTensor] = None
    past_key_values: Any = None
    hidden_states: Optional[tuple] = None
    attentions: Optional[tuple] = None


@dataclass
class BaseModelOutputWithPooling(ModelOutput):
    last_hidden_state: Optional[torch.FloatTensor] = None
    pooler_output: Optional[torch.FloatTensor] = None
    hidden_states: Optional[tuple] = None
    attentions: Optional[tuple] = None


@dataclass
class CausalLMOutputWithPast(ModelOutput):
    loss: Optional[torch.FloatTensor] = None
    logits: Optional[torch.FloatTensor] = None
    past_key_values: Any = None
    hidden_states: Optional[tuple] = None
    attentions: Optional[tuple] = None


@dataclass
class SequenceClassifierOutputWithPast(ModelOutput):
    loss: Optional[torch.FloatTensor] = None
    logits: Optional[torch.FloatTensor] = None
    past_key_values: Any = None
    hidden_states: Optional[tuple] = None
    attentions: Optional[tuple] = None


# =====================================================================================
# Section E — Activations
# =====================================================================================

ACT2FN = {
    "silu": F.silu,
    "swish": F.silu,
    "gelu": F.gelu,
    "gelu_pytorch_tanh": lambda x: F.gelu(x, approximate="tanh"),
    "gelu_new": lambda x: F.gelu(x, approximate="tanh"),
    "relu": F.relu,
    "tanh": torch.tanh,
    "sigmoid": torch.sigmoid,
}


# =====================================================================================
# Section F — init namespace
# =====================================================================================

class _InitNS:
    @staticmethod
    def ones_(t):  return nn.init.ones_(t)
    @staticmethod
    def zeros_(t): return nn.init.zeros_(t)
    @staticmethod
    def copy_(dst, src): return dst.copy_(src)
    @staticmethod
    def normal_(t, mean=0.0, std=1.0): return nn.init.normal_(t, mean=mean, std=std)
    @staticmethod
    def uniform_(t, a=0.0, b=1.0): return nn.init.uniform_(t, a=a, b=b)

init = _InitNS()


# =====================================================================================
# Section G — Cache (port of transformers.cache_utils subset used by Qwen3.5)
# =====================================================================================
# Two layer types are needed:
#   - DynamicLayer: full-attention KV cache (.keys, .values)
#   - LinearAttentionLayer: linear-attention conv/recurrent state (.conv_states, .recurrent_states)
# DynamicCache picks the layer type based on config.layer_types so the model code
# can call .update / .update_conv_state / .update_recurrent_state / .has_previous_state
# / .get_seq_length without caring which branch any given index uses.

class DynamicLayer:
    """Full-attention cache layer. Keys/values grow on each `.update()`."""
    is_attention = True

    def __init__(self):
        self.keys: Optional[torch.Tensor] = None
        self.values: Optional[torch.Tensor] = None
        self._initialized = False

    def lazy_init(self, key_states, value_states):
        self.dtype, self.device = key_states.dtype, key_states.device
        self.keys = torch.tensor([], dtype=self.dtype, device=self.device)
        self.values = torch.tensor([], dtype=self.dtype, device=self.device)
        self._initialized = True

    def update(self, key_states, value_states, *args, **kwargs):
        if not self._initialized:
            self.lazy_init(key_states, value_states)
        self.keys = torch.cat([self.keys, key_states], dim=-2)
        self.values = torch.cat([self.values, value_states], dim=-2)
        return self.keys, self.values

    def get_seq_length(self) -> int:
        if not self._initialized or self.keys.numel() == 0:
            return 0
        return self.keys.shape[-2]


class LinearAttentionLayer:
    """Linear-attention cache layer. Stores conv state (rolled) and recurrent state (overwritten).
    `has_previous_state` is a *boolean attribute* (matching the upstream API), not a method."""
    is_attention = False

    def __init__(self):
        self.conv_states: Optional[torch.Tensor] = None
        self.recurrent_states: Optional[torch.Tensor] = None
        self._conv_initialized = False
        self._recurrent_initialized = False
        self.has_previous_state: bool = False
        self.dtype = None
        self.device = None
        self.conv_kernel_size = None

    def _lazy_init_conv(self, conv_states):
        self.dtype, self.device = conv_states.dtype, conv_states.device
        self.conv_kernel_size = conv_states.shape[-1]
        self.conv_states = torch.zeros_like(conv_states)
        self._conv_initialized = True

    def _lazy_init_recurrent(self, recurrent_states):
        self.dtype = recurrent_states.dtype
        self.device = recurrent_states.device
        self.recurrent_states = torch.zeros_like(recurrent_states)
        self._recurrent_initialized = True

    def update_conv_state(self, conv_states, **kwargs):
        if not self._conv_initialized:
            self._lazy_init_conv(conv_states)
        if not self.has_previous_state:
            self.conv_states.copy_(conv_states)
            self.has_previous_state = True
        else:
            num_new = conv_states.shape[-1]
            if num_new >= self.conv_kernel_size:
                self.conv_states.copy_(conv_states[..., -self.conv_kernel_size:])
            else:
                rolled = self.conv_states.roll(shifts=-num_new, dims=-1)
                rolled[:, :, -num_new:] = conv_states
                self.conv_states.copy_(rolled)
        return self.conv_states

    def update_recurrent_state(self, recurrent_states, **kwargs):
        if not self._recurrent_initialized:
            self._lazy_init_recurrent(recurrent_states)
        self.recurrent_states.copy_(recurrent_states)
        return self.recurrent_states


class Cache:
    """Container for per-layer cache state. The model code calls `.update`,
    `.update_conv_state`, `.update_recurrent_state`, `.has_previous_state`, and
    `.get_seq_length` on this object."""

    def __init__(self, layers: Optional[list] = None, layer_class_to_replicate: Optional[type] = None):
        self.layers = list(layers) if layers is not None else []
        self.layer_class_to_replicate = layer_class_to_replicate

    def __len__(self):
        return len(self.layers)

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        # Lazy-grow the layer list when no layer_types-derived prefill occurred.
        if self.layer_class_to_replicate is not None:
            while len(self.layers) <= layer_idx:
                self.layers.append(self.layer_class_to_replicate())
        return self.layers[layer_idx].update(key_states, value_states, *args, **kwargs)

    def update_conv_state(self, conv_states, layer_idx, **kwargs):
        if not isinstance(self.layers[layer_idx], LinearAttentionLayer):
            raise ValueError("Cannot call `update_conv_state` on a non-LinearAttention layer!")
        return self.layers[layer_idx].update_conv_state(conv_states, **kwargs)

    def update_recurrent_state(self, recurrent_states, layer_idx, **kwargs):
        if not isinstance(self.layers[layer_idx], LinearAttentionLayer):
            raise ValueError("Cannot call `update_recurrent_state` on a non-LinearAttention layer!")
        return self.layers[layer_idx].update_recurrent_state(recurrent_states, **kwargs)

    def has_previous_state(self, layer_idx: Optional[int] = None) -> bool:
        if layer_idx is not None and layer_idx >= len(self.layers):
            return False
        if layer_idx is None:
            # Use the last linear-attention layer (matches upstream behavior).
            for idx in range(len(self.layers) - 1, -1, -1):
                if isinstance(self.layers[idx], LinearAttentionLayer):
                    return self.layers[idx].has_previous_state
            raise ValueError(
                "`has_previous_state` can only be called on LinearAttention layers, "
                "and the current Cache seem to only contain Attention layers."
            )
        layer = self.layers[layer_idx]
        if not isinstance(layer, LinearAttentionLayer):
            raise ValueError(
                f"You called `has_previous_state` on layer index {layer_idx}, but this layer "
                "is an Attention layer, which does not support calling it."
            )
        return layer.has_previous_state

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if layer_idx >= len(self.layers):
            return 0
        # Skip linear-attention layers (they don't track a token count) — find the
        # first attention layer to query, matching upstream behavior.
        if not isinstance(self.layers[layer_idx], DynamicLayer):
            if layer_idx != 0:
                raise ValueError(
                    f"You called `get_seq_length` on layer index {layer_idx}, which is a "
                    "LinearAttention layer."
                )
            for idx in range(len(self.layers)):
                if isinstance(self.layers[idx], DynamicLayer):
                    layer_idx = idx
                    break
            else:
                raise ValueError(
                    "`get_seq_length` can only be called on Attention layers, and the current "
                    "Cache seem to only contain LinearAttention layers."
                )
        return self.layers[layer_idx].get_seq_length()


class DynamicCache(Cache):
    """Constructs the per-layer cache list from `config.layer_types` so each layer index
    holds the right kind of state (full vs linear)."""

    def __init__(self, config=None, **_ignored):
        layers: list = []
        if config is not None:
            decoder_cfg = config.get_text_config(decoder=True)
            layer_types = getattr(decoder_cfg, "layer_types", None)
            if layer_types is None:
                layer_types = ["full_attention"] * decoder_cfg.num_hidden_layers
            for lt in layer_types:
                if lt in ("mamba", "conv", "linear_attention", "moe"):
                    layers.append(LinearAttentionLayer())
                else:
                    layers.append(DynamicLayer())
        if len(layers) == 0:
            super().__init__(layer_class_to_replicate=DynamicLayer)
        else:
            super().__init__(layers=layers)


# =====================================================================================
# Section H — RoPE init functions + dynamic_rope_update decorator
# (ported verbatim from transformers/modeling_rope_utils.py)
# =====================================================================================

def _compute_linear_scaling_rope_parameters(config=None, device=None, seq_len=None, layer_type=None):
    config.standardize_rope_params()
    rp = config.rope_parameters[layer_type] if layer_type is not None else config.rope_parameters
    factor = rp["factor"]
    base = rp["rope_theta"]
    partial_rotary_factor = rp.get("partial_rotary_factor", 1.0)
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    dim = int(head_dim * partial_rotary_factor)
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / dim))
    inv_freq = inv_freq / factor
    return inv_freq, 1.0


def _compute_proportional_rope_parameters(config=None, device=None, seq_len=None, layer_type=None, head_dim_key="head_dim"):
    config.standardize_rope_params()
    rp = config.rope_parameters[layer_type] if layer_type is not None else config.rope_parameters
    head_dim = getattr(config, head_dim_key, None) or config.hidden_size // config.num_attention_heads
    base = rp["rope_theta"]
    factor = rp.get("factor", 1.0)
    rope_proportion = rp.get("partial_rotary_factor", 1.0)
    rope_angles = int(rope_proportion * head_dim // 2)
    inv_freq_rotated = 1.0 / (
        base ** (torch.arange(0, 2 * rope_angles, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / head_dim)
    )
    nope_angles = head_dim // 2 - rope_angles
    if nope_angles > 0:
        inv_freq = torch.cat((inv_freq_rotated, torch.zeros(nope_angles, dtype=torch.float32, device=device)), dim=0)
    else:
        inv_freq = inv_freq_rotated
    inv_freq = inv_freq / factor
    return inv_freq, 1.0


def _compute_dynamic_ntk_parameters(config=None, device=None, seq_len=None, layer_type=None):
    config.standardize_rope_params()
    rp = config.rope_parameters[layer_type] if layer_type is not None else config.rope_parameters
    base = rp["rope_theta"]
    partial_rotary_factor = rp.get("partial_rotary_factor", 1.0)
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    dim = int(head_dim * partial_rotary_factor)
    factor = rp["factor"]

    if seq_len is None:
        seq_len = config.max_position_embeddings
    elif isinstance(seq_len, torch.Tensor):
        seq_len = torch.maximum(seq_len, torch.tensor(config.max_position_embeddings, dtype=seq_len.dtype, device=seq_len.device))
    else:
        seq_len = max(seq_len, config.max_position_embeddings)

    base = base * ((factor * seq_len / config.max_position_embeddings) - (factor - 1)) ** (dim / (dim - 2))
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / dim))
    return inv_freq, 1.0


def _compute_yarn_parameters(config, device=None, seq_len=None, layer_type=None):
    config.standardize_rope_params()
    rp = config.rope_parameters[layer_type] if layer_type is not None else config.rope_parameters
    base = rp["rope_theta"]
    partial_rotary_factor = rp.get("partial_rotary_factor", 1.0)
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    dim = int(head_dim * partial_rotary_factor)
    factor = rp["factor"]
    attention_factor = rp.get("attention_factor")
    mscale = rp.get("mscale")
    mscale_all_dim = rp.get("mscale_all_dim")
    original_max_position_embeddings = rp["original_max_position_embeddings"]

    if factor is None:
        factor = config.max_position_embeddings / original_max_position_embeddings

    def get_mscale(scale, m=1):
        if scale <= 1:
            return 1.0
        return 0.1 * m * math.log(scale) + 1.0

    if attention_factor is None:
        if mscale and mscale_all_dim:
            attention_factor = float(get_mscale(factor, mscale) / get_mscale(factor, mscale_all_dim))
        else:
            attention_factor = get_mscale(factor)

    beta_fast = rp.get("beta_fast") or 32
    beta_slow = rp.get("beta_slow") or 1

    def find_correction_dim(num_rot, d, b, mp):
        return (d * math.log(mp / (num_rot * 2 * math.pi))) / (2 * math.log(b))

    def find_correction_range(low_rot, high_rot, d, b, mp, truncate):
        low = find_correction_dim(low_rot, d, b, mp)
        high = find_correction_dim(high_rot, d, b, mp)
        if truncate:
            low = math.floor(low)
            high = math.ceil(high)
        return max(low, 0), min(high, d - 1)

    def linear_ramp_factor(mn, mx, d):
        if mn == mx:
            mx += 0.001
        linear = (torch.arange(d, dtype=torch.float32) - mn) / (mx - mn)
        return torch.clamp(linear, 0, 1)

    pos_freqs = base ** (torch.arange(0, dim, 2).to(device=device, dtype=torch.float) / dim)
    inv_freq_extrap = 1.0 / pos_freqs
    inv_freq_interp = 1.0 / (factor * pos_freqs)

    truncate = config.rope_parameters.get("truncate", True)
    low, high = find_correction_range(beta_fast, beta_slow, dim, base, original_max_position_embeddings, truncate)
    extrap_mask = 1 - linear_ramp_factor(low, high, dim // 2).to(device=device, dtype=torch.float)
    inv_freq = inv_freq_interp * (1 - extrap_mask) + inv_freq_extrap * extrap_mask
    return inv_freq, attention_factor


def _compute_longrope_parameters(config, device=None, seq_len=None, layer_type=None):
    config.standardize_rope_params()
    rp = config.rope_parameters[layer_type] if layer_type is not None else config.rope_parameters
    base = rp["rope_theta"]
    partial_rotary_factor = rp.get("partial_rotary_factor", 1.0)
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    dim = int(head_dim * partial_rotary_factor)

    long_factor = rp["long_factor"]
    short_factor = rp["short_factor"]
    factor = rp.get("factor")
    attention_factor = rp.get("attention_factor")
    original_max_position_embeddings = rp["original_max_position_embeddings"]

    if factor is None:
        factor = config.max_position_embeddings / original_max_position_embeddings

    if attention_factor is None:
        if factor <= 1.0:
            attention_factor = 1.0
        else:
            attention_factor = math.sqrt(1 + math.log(factor) / math.log(original_max_position_embeddings))

    if seq_len and seq_len > original_max_position_embeddings:
        ext = torch.tensor(long_factor, dtype=torch.float32, device=device)
    else:
        ext = torch.tensor(short_factor, dtype=torch.float32, device=device)
    inv_freq_shape = torch.arange(0, dim, 2, dtype=torch.int64, device=device).float() / dim
    inv_freq = 1.0 / (ext * base**inv_freq_shape)
    return inv_freq, attention_factor


def _compute_llama3_parameters(config, device=None, seq_len=None, layer_type=None):
    config.standardize_rope_params()
    rp = config.rope_parameters[layer_type] if layer_type is not None else config.rope_parameters
    base = rp["rope_theta"]
    partial_rotary_factor = rp.get("partial_rotary_factor", 1.0)
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    dim = int(head_dim * partial_rotary_factor)
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / dim))

    factor = rp["factor"]
    low_freq_factor = rp["low_freq_factor"]
    high_freq_factor = rp["high_freq_factor"]
    old_ctx = rp["original_max_position_embeddings"]

    low_wavelen = old_ctx / low_freq_factor
    high_wavelen = old_ctx / high_freq_factor
    wavelen = 2 * math.pi / inv_freq

    inv_freq_llama = torch.where(wavelen > low_wavelen, inv_freq / factor, inv_freq)
    smooth = (old_ctx / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor)
    smoothed = (1 - smooth) * inv_freq_llama / factor + smooth * inv_freq_llama
    is_medium = ~(wavelen < high_wavelen) * ~(wavelen > low_wavelen)
    inv_freq_llama = torch.where(is_medium, smoothed, inv_freq_llama)
    return inv_freq_llama, 1.0


ROPE_INIT_FUNCTIONS: dict[str, Callable] = {
    "linear": _compute_linear_scaling_rope_parameters,
    "dynamic": _compute_dynamic_ntk_parameters,
    "yarn": _compute_yarn_parameters,
    "longrope": _compute_longrope_parameters,
    "llama3": _compute_llama3_parameters,
    "proportional": _compute_proportional_rope_parameters,
}


def dynamic_rope_update(rope_forward):
    """Decorator that recomputes inv_freq for dynamic / longrope rope types when the
    sequence length grows past the cached size. For "default" (the Qwen3.5 default),
    this is a passthrough."""

    def longrope_update(self, position_ids, device, layer_type=None):
        seq_len = torch.max(position_ids) + 1
        if layer_type is None:
            rope_type = self.rope_type
            original_inv_freq = self.original_inv_freq
            prefix = ""
            original_max = self.config.rope_parameters["original_max_position_embeddings"]
        else:
            rope_type = self.rope_type[layer_type]
            original_inv_freq = getattr(self, f"{layer_type}_original_inv_freq")
            prefix = f"{layer_type}_"
            original_max = self.config.rope_parameters[layer_type]["original_max_position_embeddings"]

        if seq_len > original_max:
            if not hasattr(self, f"{layer_type}_long_inv_freq"):
                long_inv, _ = ROPE_INIT_FUNCTIONS[rope_type](
                    self.config, device, seq_len=original_max + 1, layer_type=layer_type
                )
            self.register_buffer(f"{prefix}inv_freq", long_inv, persistent=False)
            setattr(self, f"{prefix}long_inv_freq", long_inv)
        else:
            original_inv_freq = original_inv_freq.to(device)
            self.register_buffer(f"{prefix}inv_freq", original_inv_freq, persistent=False)
            setattr(self, f"{prefix}original_inv_freq", original_inv_freq)

    def dynamic_update(self, position_ids, device, layer_type=None):
        seq_len = torch.max(position_ids) + 1
        if layer_type is None:
            rope_type = self.rope_type
            max_seq_len_cached = self.max_seq_len_cached
            original_inv_freq = self.original_inv_freq
            prefix = ""
        else:
            rope_type = self.rope_type[layer_type]
            max_seq_len_cached = getattr(self, f"{layer_type}_max_seq_len_cached", self.max_seq_len_cached)
            original_inv_freq = getattr(self, f"{layer_type}_original_inv_freq")
            prefix = f"{layer_type}_"

        if seq_len > max_seq_len_cached:
            inv_freq, self.attention_scaling = ROPE_INIT_FUNCTIONS[rope_type](
                self.config, device, seq_len=seq_len, layer_type=layer_type
            )
            self.register_buffer(f"{prefix}inv_freq", inv_freq, persistent=False)
            setattr(self, f"{layer_type}_max_seq_len_cached", seq_len)

        if seq_len < self.original_max_seq_len and max_seq_len_cached > self.original_max_seq_len:
            original_inv_freq = original_inv_freq.to(device)
            self.register_buffer(f"{prefix}inv_freq", original_inv_freq, persistent=False)
            setattr(self, f"{prefix}original_inv_freq", original_inv_freq)
            setattr(self, f"{layer_type}_max_seq_len_cached", self.original_max_seq_len)

    @functools.wraps(rope_forward)
    def wrapper(self, x, position_ids, layer_type=None):
        rope_type = self.rope_type if layer_type is None else self.rope_type[layer_type]
        kwargs = {"layer_type": layer_type} if layer_type is not None else {}
        if "dynamic" in rope_type:
            dynamic_update(self, position_ids, device=x.device, **kwargs)
        elif rope_type == "longrope":
            longrope_update(self, position_ids, device=x.device, **kwargs)
        return rope_forward(self, x, position_ids, **kwargs)

    return wrapper


# =====================================================================================
# Section I — Causal mask
# =====================================================================================

def create_causal_mask(config, inputs_embeds, attention_mask, past_key_values, position_ids):
    """Build a 4D additive causal mask for eager / sdpa attention.

    For flash_attention_2 we return None — the kernel handles masking via attention_mask
    + cu_seqlens internally. Sliding window / packed sequences are NOT handled here:
    if Qwen3.5 ever sets `config.sliding_window`, extend this function.
    """
    bsz, q_len = inputs_embeds.shape[0], inputs_embeds.shape[1]
    past_len = past_key_values.get_seq_length() if past_key_values is not None else 0
    kv_len = past_len + q_len

    impl = getattr(config, "_attn_implementation", "eager")
    if impl == "flash_attention_2":
        return None

    dtype = inputs_embeds.dtype
    device = inputs_embeds.device
    min_val = torch.finfo(dtype).min

    # Upper triangle (above diagonal aligned to the END of the kv axis) gets -inf.
    mask = torch.full((q_len, kv_len), min_val, dtype=dtype, device=device)
    mask = torch.triu(mask, diagonal=past_len + 1)
    mask = mask[None, None, :, :].expand(bsz, 1, q_len, kv_len).clone()

    if attention_mask is not None and attention_mask.dim() == 2:
        # attention_mask is (bsz, kv_len) with 1=keep, 0=pad → additive form.
        pad_additive = (1.0 - attention_mask[:, None, None, :].to(dtype)) * min_val
        mask = mask + pad_additive[..., :kv_len]

    return mask


# =====================================================================================
# Section J — Attention dispatch (eager + sdpa)
# =====================================================================================

def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    bsz, n_kv, seq, dim = hidden_states.shape
    return hidden_states[:, :, None, :, :].expand(bsz, n_kv, n_rep, seq, dim).reshape(bsz, n_kv * n_rep, seq, dim)


def eager_attention_forward(module, q, k, v, attention_mask, scaling, dropout=0.0, **kwargs):
    """Standard scaled-dot-product attention. Caller passes q/k/v shaped
    (bsz, n_heads, seq, head_dim); k/v have already been repeated for GQA if needed."""
    n_rep = q.shape[1] // k.shape[1]
    if n_rep > 1:
        k = _repeat_kv(k, n_rep)
        v = _repeat_kv(v, n_rep)

    attn = torch.matmul(q, k.transpose(-1, -2)) * scaling
    if attention_mask is not None:
        attn = attn + attention_mask[..., : k.shape[-2]]
    attn = F.softmax(attn, dim=-1, dtype=torch.float32).to(q.dtype)
    attn = F.dropout(attn, p=dropout, training=module.training)
    out = torch.matmul(attn, v)
    return out.transpose(1, 2).contiguous(), attn


def sdpa_attention_forward(module, q, k, v, attention_mask, scaling, dropout=0.0, is_causal=False, **kwargs):
    n_rep = q.shape[1] // k.shape[1]
    if n_rep > 1:
        k = _repeat_kv(k, n_rep)
        v = _repeat_kv(v, n_rep)
    out = F.scaled_dot_product_attention(
        q, k, v,
        attn_mask=attention_mask,
        dropout_p=dropout if module.training else 0.0,
        scale=scaling,
        is_causal=is_causal,
    )
    return out.transpose(1, 2).contiguous(), None


class _AttentionRegistry:
    """Mimics transformers.modeling_utils.ALL_ATTENTION_FUNCTIONS with .get_interface()."""
    _impls = {
        "eager": eager_attention_forward,
        "sdpa": sdpa_attention_forward,
    }

    def get_interface(self, name, default):
        return self._impls.get(name, default)

ALL_ATTENTION_FUNCTIONS = _AttentionRegistry()


# =====================================================================================
# Section K — Utility helpers
# =====================================================================================

def is_causal_conv1d_available() -> bool:
    try:
        import causal_conv1d  # noqa: F401
        return True
    except ImportError:
        return False


def is_flash_linear_attention_available() -> bool:
    try:
        import fla  # noqa: F401
        return True
    except ImportError:
        return False


def is_flash_attention_requested(config=None, requested_attention_implementation=None, **kw) -> bool:
    impl = requested_attention_implementation if config is None else getattr(config, "_attn_implementation", "eager")
    return impl in ("flash_attention_2", "flash_attention_3")


@contextmanager
def maybe_autocast(device_type: str, dtype=None, enabled: bool = True, cache_enabled=None):
    """Mirrors transformers.utils.generic.maybe_autocast: only enter the autocast
    context if it would actually do work (already-active autocast OR enabled=True)."""
    if device_type == "meta":
        yield
        return
    if torch.is_autocast_enabled(device_type) or enabled:
        with torch.autocast(device_type, dtype=dtype, enabled=enabled, cache_enabled=cache_enabled):
            yield
    else:
        yield


# =====================================================================================
# Section L — Decorators
# =====================================================================================

def auto_docstring(*args, **kwargs):
    """No-op replacement for the docstring-injecting decorator. Handles both
    `@auto_docstring` and `@auto_docstring(checkpoint=...)` calling conventions."""
    if len(args) == 1 and callable(args[0]) and not kwargs:
        return args[0]
    def deco(fn):
        return fn
    return deco


def use_kernelized_func(*args, **kwargs):
    """No-op: we don't swap in kernelized variants of decorated functions. The pure-
    Python implementation is used regardless."""
    def deco(target):
        return target
    return deco


def torch_compilable_check(*args, **kwargs):
    """No-op: real impl is an assertion check that a value is torch.compile-friendly.
    We don't compile anything in this standalone path."""
    return True


def can_return_tuple(func):
    """Port of transformers.utils.generic.can_return_tuple. If `return_dict=False`
    is passed (or set in config), convert the ModelOutput to a tuple via .to_tuple().
    """
    @functools.wraps(func)
    def wrapper(self, *args, **kwargs):
        return_dict = getattr(self.config, "return_dict", True) if hasattr(self, "config") else True
        passed = kwargs.pop("return_dict", return_dict)
        if passed is not None:
            return_dict = passed
        out = func(self, *args, **kwargs)
        if not return_dict and not isinstance(out, tuple):
            out = out.to_tuple()
        return out
    return wrapper


_CONFIG_DEFAULT_ARGS = (
    "use_cache",
    "vision_feature_layer",
    "vision_feature_select_strategy",
    "vision_aspect_ratio",
)


def merge_with_config_defaults(func):
    """Port of transformers.utils.generic.merge_with_config_defaults (subset).

    Fills missing args from `self.config` for a fixed set of arg names. Crucially,
    if the caller does not pass `use_cache`, this pulls `self.config.use_cache` so
    the model behaves the same as if HF's full PreTrainedModel were in use.

    Also suppresses use_cache when gradient checkpointing is active during training.
    The debug_io and is_causal-config-mutation branches from upstream are dropped —
    qwen3_5.py does not exercise them.
    """
    # Walk through any wrappers (functools.wraps sets __wrapped__) to find the real
    # signature — otherwise stacking decorators like @capture_outputs above us hides
    # the named args (`use_cache`, etc.) under `*args, **kwargs`.
    real = func
    while hasattr(real, "__wrapped__"):
        real = real.__wrapped__
    code_varnames = real.__code__.co_varnames
    @functools.wraps(func)
    def wrapper(self, *args, **kwargs):
        args_list = list(args)
        for name in _CONFIG_DEFAULT_ARGS:
            if name not in code_varnames:
                continue
            arg_index = code_varnames.index(name) - 1  # -1 for self
            if 0 <= arg_index < len(args_list) and args_list[arg_index] is not None:
                value = args_list[arg_index]
            elif kwargs.get(name) is not None:
                value = kwargs[name]
            else:
                value = getattr(self.config, name, None)
            if value is None:
                continue
            if name == "use_cache" and getattr(self, "gradient_checkpointing", False) and self.training and value:
                value = False
            if 0 <= arg_index < len(args_list):
                args_list[arg_index] = value
            else:
                kwargs[name] = value
        return func(self, *args_list, **kwargs)
    return wrapper


def capture_outputs(func=None, *, tie_last_hidden_states=True):
    """Simplified port of transformers.utils.output_capturing.capture_outputs.

    The full upstream version installs forward hooks to capture intermediate hidden
    states / attentions when `output_hidden_states=True` or `output_attentions=True`.
    We don't support that (the standalone path skips HF compat machinery), but we
    DO preserve the kwargs-stripping behaviour so these args don't leak into inner
    module calls. If you later need hidden_states/attentions capture, port the
    full hook system from transformers/utils/output_capturing.py.
    """
    def _wrap(fn):
        @functools.wraps(fn)
        def wrapper(self, *args, **kwargs):
            kwargs.pop("return_dict", None)
            kwargs.pop("output_hidden_states", None)
            kwargs.pop("output_attentions", None)
            return fn(self, *args, **kwargs)
        return wrapper
    return _wrap if func is None else _wrap(func)


# =====================================================================================
# Section M — Base classes (replace transformers.PreTrainedModel & friends)
# =====================================================================================

class GenerationMixin:
    """Empty marker. We do not provide .generate() — caller writes their own decoding loop.
    Any subclass that inherits from this gets the same name on its MRO so isinstance
    checks behave the same way as upstream, but no generation methods are added."""
    pass


class PreTrainedModel(nn.Module):
    """Bare-bones replacement for transformers.PreTrainedModel.

    Only what qwen3_5.py touches at runtime:
        - self.config storage
        - _init_weights override hook
        - post_init() applies _init_weights to all submodules
        - get_input_embeddings / set_input_embeddings via base_model_prefix

    NO from_pretrained / save_pretrained / device_map / etc. The caller loads weights
    with `model.load_state_dict(...)` and is responsible for device placement.
    """

    config_class = None
    base_model_prefix = ""
    supports_gradient_checkpointing = False
    _no_split_modules: list = []
    _skip_keys_device_placement: Optional[str] = None
    _supports_flash_attn = False
    _supports_sdpa = True
    _keys_to_ignore_on_load_unexpected: list = []
    _can_record_outputs: dict = {}
    _is_stateful = False

    def __init__(self, config):
        super().__init__()
        self.config = config

    def _init_weights(self, module):
        """Default no-op. Subclasses (Qwen3_5PreTrainedModel) override."""
        return

    def post_init(self):
        self.apply(self._init_weights)
        self.tie_weights()

    def tie_weights(self):
        """If `config.tie_word_embeddings`, share lm_head.weight with the input
        embedding tensor. Real PreTrainedModel does this via `_tied_weights_keys`
        metadata; we just hard-wire the standard case to keep the shim trivial.
        """
        if not getattr(self.config, "tie_word_embeddings", False):
            return
        lm_head = getattr(self, "lm_head", None)
        if lm_head is None:
            return
        in_emb = self.get_input_embeddings()
        if in_emb is None:
            return
        # Share the underlying parameter so optimizer + load_state_dict see one tensor.
        lm_head.weight = in_emb.weight

    def get_input_embeddings(self):
        # First check for an `embed_tokens` directly on self (true for Qwen3_5TextModel).
        # Otherwise look up the sub-module pointed to by base_model_prefix and try its
        # embed_tokens (true for wrappers like Qwen3_5ForCausalLM whose `self.model`
        # is a Qwen3_5TextModel).
        own = getattr(self, "embed_tokens", None)
        if own is not None:
            return own
        base = getattr(self, self.base_model_prefix, None) if self.base_model_prefix else None
        if base is None:
            return None
        return base.get_input_embeddings() if hasattr(base, "get_input_embeddings") else getattr(base, "embed_tokens", None)

    def set_input_embeddings(self, value):
        if hasattr(self, "embed_tokens"):
            self.embed_tokens = value
            return
        base = getattr(self, self.base_model_prefix, None) if self.base_model_prefix else None
        if base is not None:
            if hasattr(base, "set_input_embeddings"):
                base.set_input_embeddings(value)
            else:
                base.embed_tokens = value

    def get_output_embeddings(self):
        return getattr(self, "lm_head", None)

    @classmethod
    def _from_config(cls, config, **kwargs):
        """Construct an instance from a config. Real PreTrainedModel handles attn-impl
        autodetection and dtype here; we only need the basic constructor to satisfy
        the call sites in qwen3_5.py."""
        return cls(config, **kwargs)


class GradientCheckpointingLayer(nn.Module):
    """Port of transformers/modeling_layers.py:GradientCheckpointingLayer.

    Suppresses use_cache and past_key_value(s) when gradient checkpointing is active
    during training; otherwise passes through to nn.Module.__call__ unchanged.
    """
    gradient_checkpointing = False

    def __call__(self, *args, **kwargs):
        if self.gradient_checkpointing and self.training:
            # Match upstream: only rewrite when the value is truthy (so use_cache=False is left alone).
            if kwargs.get("use_cache"):
                kwargs["use_cache"] = False
            for k in ("past_key_value", "past_key_values", "layer_past"):
                if kwargs.get(k) is not None:
                    kwargs[k] = None
            return self._gradient_checkpointing_func(partial(super().__call__, **kwargs), *args)
        return super().__call__(*args, **kwargs)
