"""Sample and print G completions from a checkpoint, with per-row rewards.

Usage:
    python -m reasoning_model.training.inspect_rollouts \\
        --checkpoint ./runs/grpo-gsm8k/step-100 \\
        --prompt "What is 7 * 8?" --gold 56 --G 4
"""
from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch

from reasoning_model.engine.inference_engine import Qwen3_5InferenceEngine
from reasoning_model.training.dataset import build_prompt
from reasoning_model.training.rewards import compose_rewards


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--prompt", required=True, help="Math problem in plain text")
    ap.add_argument("--gold", required=True, help="Ground-truth numeric answer")
    ap.add_argument("--G", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=384)
    ap.add_argument("--temperature", type=float, default=1.0)
    args = ap.parse_args()

    engine = Qwen3_5InferenceEngine.from_pretrained(
        args.checkpoint, device="cuda", dtype=torch.bfloat16,
    )
    prompts = [build_prompt(args.prompt)] * args.G
    out = engine.generate(
        prompts,
        max_new_tokens=args.max_new_tokens,
        do_sample=True,
        temperature=args.temperature,
    )
    sequences = out["sequences"]
    attn = out["attention_mask"]
    T_prompt_max = sequences.shape[1] - args.max_new_tokens

    for i in range(args.G):
        pl = int(attn[i, :T_prompt_max].sum())
        resp_ids = sequences[i, pl:].tolist()
        for k, tid in enumerate(resp_ids):
            if tid in engine.eos_token_ids:
                resp_ids = resp_ids[: k + 1]
                break
        text = engine.tokenizer.decode(resp_ids)
        r = compose_rewards(text, args.gold)
        print("=" * 70)
        print(f"[rollout {i + 1}/{args.G}]  reward={r['total']:.2f}  "
              f"(fmt={r['format']:.1f} acc={r['accuracy']:.1f})")
        print("-" * 70)
        print(text.strip())
    print("=" * 70)


if __name__ == "__main__":
    main()
