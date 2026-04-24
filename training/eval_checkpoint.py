"""Evaluate a (trained or base) checkpoint on a held-out GSM8K sample.

Usage:
    python -m reasoning_model.training.eval_checkpoint \\
        --checkpoint /root/qwen3.5-0.8b --n 50 --seed 0

Prints accuracy, format rate, and avg response length on a deterministic
seed-selected sample. Used for before/after comparison in training reports.
"""
from __future__ import annotations

import argparse
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch

from reasoning_model.engine.inference_engine import Qwen3_5InferenceEngine
from reasoning_model.training.dataset import build_prompt, load_jsonl
from reasoning_model.training.rewards import compose_rewards


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--dataset-jsonl", default="/workspace/.cache/gsm8k/gsm8k_train.jsonl")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=25, help="Eval microbatch to cap VRAM")
    args = ap.parse_args()

    engine = Qwen3_5InferenceEngine.from_pretrained(
        args.checkpoint, device="cuda", dtype=torch.bfloat16,
    )
    rs = load_jsonl(args.dataset_jsonl)
    random.seed(args.seed)
    sample = random.sample(rs, args.n)

    prompts_all = [build_prompt(r["question"]) for r in sample]
    golds_all = [r["gold"] for r in sample]

    correct = 0
    format_hits = 0
    total_len = 0
    for s in range(0, args.n, args.batch):
        e = min(args.n, s + args.batch)
        out = engine.generate(
            prompts_all[s:e],
            max_new_tokens=args.max_new_tokens,
            do_sample=True,
            temperature=args.temperature,
        )
        sequences = out["sequences"]
        attn = out["attention_mask"]
        T_prompt_max = sequences.shape[1] - args.max_new_tokens
        for i in range(e - s):
            pl = int(attn[i, :T_prompt_max].sum())
            resp_ids = sequences[i, pl:].tolist()
            for k, tid in enumerate(resp_ids):
                if tid in engine.eos_token_ids:
                    resp_ids = resp_ids[: k + 1]
                    break
            text = engine.tokenizer.decode(resp_ids)
            r = compose_rewards(text, golds_all[s + i])
            correct += int(r["accuracy"] == 1.0)
            format_hits += int(r["format"] > 0.99)
            total_len += len(resp_ids)

    print(f"checkpoint: {args.checkpoint}")
    print(f"  n={args.n}, T={args.temperature}, max_new={args.max_new_tokens}, seed={args.seed}")
    print(f"  accuracy:   {correct}/{args.n} = {correct / args.n:.2%}")
    print(f"  format:     {format_hits}/{args.n} = {format_hits / args.n:.2%}")
    print(f"  resp_len:   {total_len / args.n:.1f} tokens mean")


if __name__ == "__main__":
    main()
