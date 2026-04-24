"""
End-to-end inference demo for the Qwen3.5 model.

Two modes:

  python -m reasoning_model.cli.infer dummy
      Build a tiny random-weights model and run greedy + sampling generation on
      integer token IDs (no tokenizer required). Confirms the inference plumbing.

  python -m reasoning_model.cli.infer real /path/to/Qwen3.5-XB \
      --prompt "Explain RoPE in one paragraph."
      Load real pretrained weights with `loader.load_pretrained`, load the
      tokenizer from the same directory (requires the `tokenizers` package),
      format the prompt with ChatML, and stream the generated response.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch

from reasoning_model.configs.qwen3_5 import Qwen3_5TextConfig
from reasoning_model.models.qwen3_5 import Qwen3_5ForCausalLM
from reasoning_model.engine import chat, generate


# =====================================================================================
# Dummy demo: tiny random-weights model, integer IDs, no tokenizer
# =====================================================================================

def dummy_demo() -> None:
    print("=" * 60)
    print("Dummy demo (random weights, integer IDs)")
    print("=" * 60)

    cfg = Qwen3_5TextConfig(
        vocab_size=128, hidden_size=64, intermediate_size=128,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
        head_dim=16, max_position_embeddings=128,
        rope_parameters={"rope_theta": 10000.0, "rope_type": "default"},
        layer_types=["linear_attention", "full_attention", "linear_attention", "full_attention"],
        linear_num_key_heads=2, linear_num_value_heads=4,
        linear_key_head_dim=16, linear_value_head_dim=16, linear_conv_kernel_dim=4,
        eos_token_id=42,
    )
    torch.manual_seed(0)
    model = Qwen3_5ForCausalLM(cfg).eval()

    prompt_ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
    print(f"prompt: {prompt_ids[0].tolist()}")

    print("\n[greedy decode]")
    out = generate(model, prompt_ids, max_new_tokens=12, do_sample=False, eos_token_id=42)
    print(f"output: {out[0].tolist()}")

    print("\n[sampling: temperature=0.8, top_p=0.9]")
    out = generate(
        model, prompt_ids,
        max_new_tokens=12, do_sample=True, temperature=0.8, top_p=0.9,
        eos_token_id=42,
    )
    print(f"output: {out[0].tolist()}")


# =====================================================================================
# Real checkpoint: load weights + tokenizer, run a chat completion
# =====================================================================================

def real_demo(model_dir: str, prompt: str, stream: bool, max_new: int, dtype_str: str) -> None:
    from reasoning_model.engine import load_pretrained

    model_dir = Path(model_dir)
    print(f"Loading model from {model_dir} ...")

    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype_str]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_pretrained(model_dir, dtype=dtype, device=device)
    print(f"  device={device}, dtype={dtype}, model={type(model).__name__}")

    # Load tokenizer (the `tokenizers` package can read tokenizer.json directly,
    # no transformers dependency).
    tok_path = model_dir / "tokenizer.json"
    if not tok_path.exists():
        raise FileNotFoundError(
            f"No tokenizer.json found in {model_dir}. Either copy one in, or pass an "
            "explicit tokenizer path / use transformers' AutoTokenizer."
        )

    try:
        from tokenizers import Tokenizer
    except ImportError:
        sys.exit("Install `tokenizers`: pip install tokenizers")

    tokenizer = Tokenizer.from_file(str(tok_path))
    print(f"  tokenizer vocab: {tokenizer.get_vocab_size()} tokens")

    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": prompt},
    ]

    print("\n--- Response ---")
    if stream:
        chat(
            model, tokenizer, messages,
            max_new_tokens=max_new, do_sample=True, temperature=0.7, top_p=0.9,
            stream=True,
        )
    else:
        text = chat(
            model, tokenizer, messages,
            max_new_tokens=max_new, do_sample=True, temperature=0.7, top_p=0.9,
        )
        print(text)


# =====================================================================================
# CLI
# =====================================================================================

def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("dummy", help="random-weights smoke test (no tokenizer)")

    real = sub.add_parser("real", help="load a real checkpoint and chat with it")
    real.add_argument("model_dir", help="directory containing config.json + *.safetensors + tokenizer.json")
    real.add_argument("--prompt", default="Explain RoPE in one paragraph.")
    real.add_argument("--max-new", type=int, default=256)
    real.add_argument("--no-stream", action="store_true")
    real.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")

    args = p.parse_args()

    if args.cmd == "dummy":
        dummy_demo()
    else:
        real_demo(args.model_dir, args.prompt, stream=not args.no_stream, max_new=args.max_new, dtype_str=args.dtype)


if __name__ == "__main__":
    main()
