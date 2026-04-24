"""
Interactive text generation with Gemma 4 E2B.

Usage:
    # Fast start (no compile, ~22 tok/s)
    cd /workspace && python3 reasoning_model/cli/chat_gemma4.py

    # Compiled (slow first response ~60s, then ~65 tok/s)
    cd /workspace && python3 reasoning_model/cli/chat_gemma4.py --compile

    # Custom prompt
    cd /workspace && python3 reasoning_model/cli/chat_gemma4.py --prompt "Explain quantum computing"
"""

import sys
import os
import argparse

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
from transformers import AutoTokenizer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prompt", default="What is the meaning of life?", help="Input prompt")
    p.add_argument("--max-tokens", type=int, default=128, help="Max tokens to generate")
    p.add_argument("--compile", action="store_true", help="Use torch.compile (slow first call, fast after)")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    model_dir = "/workspace/.hf_home/gemma-4-e2b-it"

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)

    print(f"Loading model{' + compiling' if args.compile else ''}...")
    if args.compile:
        from reasoning_model.engine.optimized_inference import OptimizedGemma4InferenceEngine
        engine = OptimizedGemma4InferenceEngine.from_pretrained(
            model_dir,
            device=args.device,
            dtype=torch.bfloat16,
            compile_mode="default",
            max_cache_len=2048,
        )
    else:
        from reasoning_model.engine import Gemma4InferenceEngine
        engine = Gemma4InferenceEngine.from_pretrained(
            model_dir,
            device=args.device,
            dtype=torch.bfloat16,
        )

    print(f"\nPrompt: {args.prompt}")
    print("=" * 60)

    # Tokenize prompt
    input_ids = tokenizer.encode(args.prompt, add_special_tokens=False)
    if tokenizer.bos_token_id is not None and (not input_ids or input_ids[0] != tokenizer.bos_token_id):
        input_ids = [tokenizer.bos_token_id] + input_ids

    # Track generated text for printing
    generated_text = ""

    def on_token(token_id: int):
        nonlocal generated_text
        text = tokenizer.decode([token_id], skip_special_tokens=False)
        print(text, end="", flush=True)
        generated_text += text

    import time
    t0 = time.time()

    result = engine.generate(
        [input_ids],
        max_new_tokens=args.max_tokens,
        do_sample=True,
        temperature=args.temperature,
        top_p=args.top_p,
        eos_token_id=tokenizer.eos_token_id,
        tokenizer=tokenizer,
        on_token=on_token if not args.compile else None,  # streaming disabled with compile
    )

    elapsed = time.time() - t0
    seq = result["sequences"][0]
    n_prompt = len(input_ids)
    n_gen = len(seq) - n_prompt

    if args.compile:
        # Print all at once since streaming disabled
        full_text = tokenizer.decode(seq[n_prompt:], skip_special_tokens=True)
        print(full_text)

    print("\n" + "=" * 60)
    print(f"Generated {n_gen} tokens in {elapsed:.2f}s = {n_gen/elapsed:.1f} tok/s")


if __name__ == "__main__":
    main()
