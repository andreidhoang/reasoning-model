"""
Test script for the custom Gemma4 model implementation.
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
from reasoning_model.models.gemma4 import (
    Gemma4Config,
    Gemma4TextConfig,
    Gemma4VisionConfig,
    Gemma4AudioConfig,
    Gemma4ForConditionalGeneration,
    Gemma4TextModel,
    Gemma4VisionModel,
    Gemma4AudioModel,
    Gemma4ForCausalLM,
)


def test_text_only():
    print("=" * 60)
    print("Testing Gemma4TextModel")
    print("=" * 60)
    text_config = Gemma4TextConfig(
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
        rope_parameters={
            "full_attention": {"rope_type": "default", "rope_theta": 10000.0},
        },
        hidden_size_per_layer_input=0,
    )
    model = Gemma4TextModel(text_config)
    model.eval()

    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, text_config.vocab_size, (batch_size, seq_len))
    with torch.no_grad():
        outputs = model(input_ids)
    print(f"  Output shape: {outputs.last_hidden_state.shape}")
    assert outputs.last_hidden_state.shape == (batch_size, seq_len, text_config.hidden_size)
    print("  PASSED")


def test_causal_lm():
    print("=" * 60)
    print("Testing Gemma4ForCausalLM")
    print("=" * 60)
    text_config = Gemma4TextConfig(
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
        rope_parameters={
            "full_attention": {"rope_type": "default", "rope_theta": 10000.0},
        },
        hidden_size_per_layer_input=0,
    )
    model = Gemma4ForCausalLM(text_config)
    model.eval()

    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, text_config.vocab_size, (batch_size, seq_len))
    with torch.no_grad():
        outputs = model(input_ids)
    print(f"  Logits shape: {outputs.logits.shape}")
    assert outputs.logits.shape == (batch_size, seq_len, text_config.vocab_size)
    print("  PASSED")


def test_vision_encoder():
    print("=" * 60)
    print("Testing Gemma4VisionModel")
    print("=" * 60)
    vision_config = Gemma4VisionConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=16,
        patch_size=8,
        position_embedding_size=64,
        pooling_kernel_size=2,
        max_position_embeddings=512,
        rope_parameters={"rope_type": "default", "rope_theta": 100.0},
    )
    model = Gemma4VisionModel(vision_config)
    model.eval()

    batch_size = 1
    num_patches = 36
    pixel_values = torch.randn(batch_size, num_patches, 3 * vision_config.patch_size ** 2)
    pixel_position_ids = torch.stack([
        torch.tensor([[x, y] for x in range(6) for y in range(6)]),
    ], dim=0)
    with torch.no_grad():
        outputs = model(pixel_values, pixel_position_ids)
    print(f"  Output shape: {outputs.last_hidden_state.shape}")
    assert outputs.last_hidden_state.dim() == 2
    print("  PASSED")


def test_audio_encoder():
    print("=" * 60)
    print("Testing Gemma4AudioModel")
    print("=" * 60)
    audio_config = Gemma4AudioConfig(
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        attention_chunk_size=12,
        attention_context_left=13,
        attention_context_right=0,
        output_proj_dims=64,
    )
    model = Gemma4AudioModel(audio_config)
    model.eval()

    batch_size, seq_len, num_features = 1, 48, 128
    input_features = torch.randn(batch_size, seq_len, num_features)
    attention_mask = torch.ones(batch_size, seq_len, dtype=torch.bool)
    with torch.no_grad():
        outputs = model(input_features, attention_mask)
    print(f"  Output shape: {outputs.last_hidden_state.shape}")
    assert outputs.last_hidden_state.dim() == 3
    print("  PASSED")


def test_multimodal():
    print("=" * 60)
    print("Testing Gemma4ForConditionalGeneration (multimodal)")
    print("=" * 60)
    text_config = Gemma4TextConfig(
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
        rope_parameters={
            "full_attention": {"rope_type": "default", "rope_theta": 10000.0},
        },
        hidden_size_per_layer_input=0,
    )
    vision_config = Gemma4VisionConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=16,
        patch_size=8,
        position_embedding_size=64,
        pooling_kernel_size=2,
        max_position_embeddings=512,
        rope_parameters={"rope_type": "default", "rope_theta": 100.0},
    )
    config = Gemma4Config(text_config=text_config, vision_config=vision_config)
    model = Gemma4ForConditionalGeneration(config)
    model.eval()

    batch_size = 1
    seq_len = 10
    input_ids = torch.randint(0, text_config.vocab_size, (batch_size, seq_len))
    with torch.no_grad():
        outputs = model(input_ids)
    print(f"  Logits shape: {outputs.logits.shape}")
    assert outputs.logits.shape == (batch_size, seq_len, text_config.vocab_size)
    print("  PASSED")


if __name__ == "__main__":
    test_text_only()
    test_causal_lm()
    test_vision_encoder()
    test_audio_encoder()
    test_multimodal()
    print("\n" + "=" * 60)
    print("All tests passed!")
    print("=" * 60)
