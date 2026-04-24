"""
Qwen3.5 model configurations.

This file is the single source of truth for the Qwen3.5 config dataclasses
(`Qwen3_5TextConfig`, `Qwen3_5VisionConfig`, `Qwen3_5Config`) and the named preset
factories (`qwen35_0p8b`, `qwen35_9b`, `qwen35_a3_35b_moe`, ...).

`reasoning_model/compat/hf_compat.py` re-exports the dataclasses so existing
imports keep working — but new code should import from here directly.

WARNING: The preset factory values (0.8B / 9B / A3-35B) are EXTRAPOLATED templates,
not authoritative checkpoint specs. For real checkpoints, use
`reasoning_model.loader.load_pretrained(dir)` — it reads the checkpoint's own
`config.json` and overrides these defaults.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional


# =====================================================================================
# Config dataclasses (ported from transformers/models/qwen3_5/configuration_qwen3_5.py)
# =====================================================================================
# The original configs inherit `PreTrainedConfig` (from huggingface_hub `@strict`
# dataclass). We use plain `@dataclass` and inline only the methods that the model
# code reads.

class _ConfigBase:
    """Mixin providing the few config helpers the model code calls."""

    # Default attention implementation. The original PreTrainedConfig sets this in
    # __post_init__; the model code reads `config._attn_implementation` to pick the kernel.
    _attn_implementation: str = "eager"

    # `return_dict` controls the can_return_tuple decorator behaviour.
    return_dict: bool = True

    def standardize_rope_params(self):
        """No-op stub. The real PreTrainedConfig massages legacy rope params into the
        modern dict-of-dicts form. We assume callers already use the modern form
        (`rope_parameters={"rope_theta": ..., "rope_type": "default"}`)."""
        return

    def get_text_config(self, decoder: bool = True):
        """Return the text-side config. For text-only configs this is `self`;
        for multimodal configs (Qwen3_5Config) the subclass overrides."""
        return self


@dataclass
class Qwen3_5TextConfig(_ConfigBase):
    """Text-side config for Qwen3.5. Field defaults mirror the upstream values."""

    model_type: str = "qwen3_5_text"

    vocab_size: int = 248320
    hidden_size: int = 4096
    intermediate_size: int = 12288
    num_hidden_layers: int = 32
    num_attention_heads: int = 16
    num_key_value_heads: int = 4
    hidden_act: str = "silu"
    max_position_embeddings: int = 32768
    initializer_range: float = 0.02
    rms_norm_eps: float = 1e-6
    use_cache: bool = True
    tie_word_embeddings: bool = False
    rope_parameters: Optional[dict] = None
    attention_bias: bool = False
    attention_dropout: float = 0.0
    head_dim: int = 256
    linear_conv_kernel_dim: int = 4
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 32
    layer_types: Optional[list] = None
    pad_token_id: Optional[int] = None
    bos_token_id: Optional[int] = None
    eos_token_id: Optional[int] = None

    # MoE settings. `num_experts == 0` ⇒ dense MLP everywhere (the default — current
    # Qwen3.5 dense variants). `num_experts > 0` ⇒ MoE replaces the MLP starting at
    # layer index `first_k_dense_replace`.
    num_experts: int = 0
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 0
    norm_topk_prob: bool = True
    first_k_dense_replace: int = 0
    shared_expert_intermediate_size: int = 0  # 0 ⇒ no shared expert

    # Fields present in real Qwen3.5 checkpoints. Most are not consumed by our model
    # code but are accepted for round-trippability with the upstream config.json.
    attn_output_gate: bool = True            # always-on in our model (q_proj emits head_dim*2)
    mlp_only_layers: list = None             # layers forced to dense MLP regardless of num_experts
    mtp_num_hidden_layers: int = 0           # multi-token-prediction head depth (we don't use MTP)
    mtp_use_dedicated_embeddings: bool = False
    mamba_ssm_dtype: str = "float32"         # internal dtype for SSM math; advisory
    full_attention_interval: int = 4         # consumed by __post_init__ to build layer_types
    dtype: str = "bfloat16"                  # advisory; real dtype set at load time

    # PreTrainedConfig-style runtime fields read by the model code or our shims
    _attn_implementation: str = "eager"
    return_dict: bool = True
    output_attentions: bool = False
    output_hidden_states: bool = False
    num_labels: int = 2
    problem_type: Optional[str] = None
    is_causal: Optional[bool] = None
    sliding_window: Optional[int] = None
    attention_chunk_size: Optional[int] = None

    def __post_init__(self, **kwargs):
        if self.rope_parameters is None:
            self.rope_parameters = {"rope_theta": 10000.0, "rope_type": "default", "partial_rotary_factor": 0.25}
        else:
            self.rope_parameters.setdefault("rope_theta", 10000.0)
            self.rope_parameters.setdefault("rope_type", "default")
            self.rope_parameters.setdefault("partial_rotary_factor", 0.25)

        if self.layer_types is None:
            interval = self.full_attention_interval
            self.layer_types = [
                "linear_attention" if bool((i + 1) % interval) else "full_attention"
                for i in range(self.num_hidden_layers)
            ]
        if self.mlp_only_layers is None:
            self.mlp_only_layers = []

        # `dtype` arrives from JSON as a string ("bfloat16"); convert to torch.dtype so
        # the model code can pass it straight to torch.empty(dtype=...).
        if isinstance(self.dtype, str):
            import torch
            _dtype_map = {
                "bfloat16": torch.bfloat16, "float16": torch.float16, "fp16": torch.float16,
                "float32": torch.float32, "fp32": torch.float32, "float64": torch.float64,
                "bf16": torch.bfloat16,
            }
            self.dtype = _dtype_map.get(self.dtype, torch.bfloat16)


@dataclass
class Qwen3_5VisionConfig(_ConfigBase):
    model_type: str = "qwen3_5_vision"

    depth: int = 27
    hidden_size: int = 1152
    hidden_act: str = "gelu_pytorch_tanh"
    intermediate_size: int = 4304
    num_heads: int = 16
    in_channels: int = 3
    patch_size: int = 16
    spatial_merge_size: int = 2
    temporal_patch_size: int = 2
    out_hidden_size: int = 3584
    num_position_embeddings: int = 2304
    initializer_range: float = 0.02
    # Real-config extras (advisory or model-side optional)
    deepstack_visual_indexes: list = None
    dtype: str = "bfloat16"

    _attn_implementation: str = "eager"
    return_dict: bool = True

    def __post_init__(self):
        if self.deepstack_visual_indexes is None:
            self.deepstack_visual_indexes = []


@dataclass
class Qwen3_5Config(_ConfigBase):
    model_type: str = "qwen3_5"

    text_config: Any = None
    vision_config: Any = None

    image_token_id: int = 248056
    video_token_id: int = 248057
    vision_start_token_id: int = 248053
    vision_end_token_id: int = 248054
    tie_word_embeddings: bool = False

    _attn_implementation: str = "eager"
    return_dict: bool = True

    def __post_init__(self):
        if isinstance(self.vision_config, dict):
            self.vision_config = Qwen3_5VisionConfig(**self.vision_config)
        elif self.vision_config is None:
            self.vision_config = Qwen3_5VisionConfig()

        if isinstance(self.text_config, dict):
            self.text_config = Qwen3_5TextConfig(**self.text_config)
        elif self.text_config is None:
            self.text_config = Qwen3_5TextConfig()

        # Propagate the requested attention implementation to sub-configs so the
        # ALL_ATTENTION_FUNCTIONS dispatch picks the right kernel everywhere.
        self.text_config._attn_implementation = self._attn_implementation
        self.vision_config._attn_implementation = self._attn_implementation

    def get_text_config(self, decoder: bool = True):
        return self.text_config


# =====================================================================================
# Named preset factories
# =====================================================================================

def qwen35_0p8b() -> Qwen3_5TextConfig:
    """~0.8B dense Qwen3.5 variant. Tied embeddings (typical for small models)."""
    return Qwen3_5TextConfig(
        vocab_size=151936,
        hidden_size=1024,
        intermediate_size=3072,
        num_hidden_layers=24,
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=64,
        max_position_embeddings=32768,
        rope_parameters={"rope_theta": 1_000_000.0, "rope_type": "default"},
        rms_norm_eps=1e-6,
        tie_word_embeddings=True,
        linear_num_key_heads=4,
        linear_num_value_heads=8,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        linear_conv_kernel_dim=4,
        num_experts=0,
    )


def qwen35_9b() -> Qwen3_5TextConfig:
    """~9B dense Qwen3.5 variant."""
    return Qwen3_5TextConfig(
        vocab_size=151936,
        hidden_size=3584,
        intermediate_size=12288,
        num_hidden_layers=32,
        num_attention_heads=28,
        num_key_value_heads=4,
        head_dim=128,
        max_position_embeddings=32768,
        rope_parameters={"rope_theta": 1_000_000.0, "rope_type": "default"},
        rms_norm_eps=1e-6,
        tie_word_embeddings=False,
        linear_num_key_heads=8,
        linear_num_value_heads=16,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        num_experts=0,
    )


def qwen35_a3_35b_moe() -> Qwen3_5TextConfig:
    """~35B-total / ~3B-activated MoE Qwen3.5 variant.

    "A3" is shorthand for "Activated 3B" — at any token only `num_experts_per_tok`
    experts run, giving roughly 3B activated FLOPs per forward pass.

    Total parameter accounting (rough):
      experts contribution per layer  = num_experts * 3 * hidden_size * moe_intermediate_size
                                     = 128 * 3 * 2048 * 768  ≈ 0.6B
      attention/norms per layer       ≈ 0.05B
      → ~0.65B/layer * 48 layers     ≈ 31B + embeds/lm_head ≈ 34-35B total
    """
    return Qwen3_5TextConfig(
        vocab_size=151936,
        hidden_size=2048,
        intermediate_size=6144,           # used only for the first_k_dense_replace dense layers
        num_hidden_layers=48,
        num_attention_heads=32,
        num_key_value_heads=4,
        head_dim=128,
        max_position_embeddings=32768,
        rope_parameters={"rope_theta": 1_000_000.0, "rope_type": "default"},
        rms_norm_eps=1e-6,
        tie_word_embeddings=False,
        linear_num_key_heads=8,
        linear_num_value_heads=16,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        # MoE
        num_experts=128,
        num_experts_per_tok=8,
        moe_intermediate_size=768,
        norm_topk_prob=True,
        first_k_dense_replace=0,
        shared_expert_intermediate_size=0,
    )


def qwen35_vl_a3_35b() -> Qwen3_5Config:
    """A3-35B MoE wrapped with a default vision encoder for the multimodal model."""
    return Qwen3_5Config(
        text_config=qwen35_a3_35b_moe(),
        vision_config=Qwen3_5VisionConfig(out_hidden_size=2048),  # match text hidden_size
    )


PRESETS = {
    "0.8b":      qwen35_0p8b,
    "9b":        qwen35_9b,
    "a3-35b":    qwen35_a3_35b_moe,
    "vl-a3-35b": qwen35_vl_a3_35b,
}


def count_parameters(model) -> int:
    return sum(p.numel() for p in model.parameters())


def estimate(model) -> str:
    """Pretty parameter count: e.g. '8.92 B'."""
    n = count_parameters(model)
    if n >= 1e9:
        return f"{n/1e9:.2f} B"
    if n >= 1e6:
        return f"{n/1e6:.2f} M"
    return f"{n/1e3:.1f} K"


__all__ = [
    "Qwen3_5TextConfig",
    "Qwen3_5VisionConfig",
    "Qwen3_5Config",
    "qwen35_0p8b",
    "qwen35_9b",
    "qwen35_a3_35b_moe",
    "qwen35_vl_a3_35b",
    "PRESETS",
    "count_parameters",
    "estimate",
]
