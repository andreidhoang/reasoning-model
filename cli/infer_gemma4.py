"""
Gemma 4 E2B inference examples using the custom engine.

Demonstrates:
    - loading from a HuggingFace checkpoint
    - greedy and sampling generation
    - batched generation
    - log-probability extraction
    - streaming output
"""

import sys
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
from transformers import AutoTokenizer

from reasoning_model.engine import Gemma4InferenceEngine


def main():
    model_dir = "/workspace/.hf_home/gemma-4-e2b-it"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 60)
    print("Gemma 4 E2B Inference Engine Demo")
    print("=" * 60)

    print("\n[1/5] Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)

    print("[2/5] Loading model into engine...")
    torch.cuda.empty_cache()
    engine = Gemma4InferenceEngine.from_pretrained(
        model_dir,
        device=device,
        dtype=torch.bfloat16,
    )
    print(f"      Parameters: {engine.count_parameters() / 1e9:.2f}B")
    print(f"      VRAM: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

    print("\n[3/5] Greedy generation")
    prompts = [
        "What is the capital of France?",
        "Solve: 2 + 2 =",
    ]
    for prompt in prompts:
        result = engine.generate(
            [prompt],
            max_new_tokens=20,
            do_sample=False,
            tokenizer=tokenizer,
        )
        text = tokenizer.decode(result["sequences"][0], skip_special_tokens=True)
        print(f"  Prompt: {prompt}")
        print(f"  Output: {text}")
        print()

    print("[4/5] Sampling generation with temperature")
    result = engine.generate(
        ["Once upon a time,"],
        max_new_tokens=30,
        do_sample=True,
        temperature=0.8,
        top_p=0.9,
        top_k=50,
        tokenizer=tokenizer,
    )
    text = tokenizer.decode(result["sequences"][0], skip_special_tokens=True)
    print(f"  Output: {text}")

    print("\n[5/5] Batched generation")
    result = engine.generate(
        ["The color of the sky is", "Water boils at"],
        max_new_tokens=12,
        do_sample=False,
        tokenizer=tokenizer,
    )
    for i, ids in enumerate(result["sequences"]):
        text = tokenizer.decode(ids, skip_special_tokens=True)
        print(f"  [{i}] {text}")

    print("\n" + "=" * 60)
    print("All demos completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
