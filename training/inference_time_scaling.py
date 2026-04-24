"""
Scratchpad for experimenting with inference-time scaling methods
(chain-of-thought, self-consistency, best-of-N, tree search, etc.).

Run:
    python -m reasoning_model.dev.inference_time_scaling \
        --model-dir /path/to/Qwen3.5-0.8B \
        --prompt "A farmer has 17 sheep, all but 9 run away. How many are left?"
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch

from reasoning_model.engine import generate, load_pretrained
from reasoning_model.engine.chatml import format_chatml


# =====================================================================================
# Model + tokenizer loading
# =====================================================================================

def load_model_and_tokenizer(
    model_dir: str | Path,
    *,
    dtype: torch.dtype = torch.bfloat16,
    device: str | None = None,
):
    model_dir = Path(model_dir)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    model = load_pretrained(model_dir, dtype=dtype, device=device)

    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))

    return model, tokenizer


# =====================================================================================
# Text generation
# =====================================================================================

@torch.no_grad()
def generate_text(
    model,
    tokenizer,
    prompt: str,
    *,
    system: str | None = None,
    max_new_tokens: int = 512,
    do_sample: bool = True,
    temperature: float = 0.7,
    top_p: float = 0.9,
    top_k: int = 0,
    return_logprob: bool = False,
) -> str | tuple[str, float]:
    """Format a single user prompt as ChatML, generate, return just the new text.

    If `return_logprob=True`, return `(text, avg_logprob)` where `avg_logprob` is
    the mean per-token log-probability of the generated tokens under the raw
    (unscaled) softmax. Used by Best-of-N scoring and SC tie-breaking.
    """
    messages = []
    if system is not None:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    chatml = format_chatml(messages, add_generation_prompt=True)
    encoded = tokenizer.encode(chatml)
    prompt_ids = encoded.ids if hasattr(encoded, "ids") else encoded

    device = next(model.parameters()).device
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    eos_token_id = None
    if hasattr(tokenizer, "token_to_id"):
        im_end = tokenizer.token_to_id("<|im_end|>")
        if im_end is not None:
            eos_token_id = im_end

    result = generate(
        model, input_ids,
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        eos_token_id=eos_token_id,
        return_logprobs=return_logprob,
    )
    if return_logprob:
        out_ids, logprobs = result
        new_ids = out_ids[0, input_ids.size(1):].tolist()
        text = tokenizer.decode(new_ids)
        n = logprobs.size(-1)
        avg_lp = float(logprobs[0].mean().item()) if n > 0 else 0.0
        return text, avg_lp

    new_ids = result[0, input_ids.size(1):].tolist()
    return tokenizer.decode(new_ids)


# =====================================================================================
# Test-time scaling experiments — add your methods here
# =====================================================================================

COT_SYSTEM = (
    "You are a careful reasoner. Think step by step inside <think>...</think> tags, "
    "then give the final answer on a new line starting with 'Answer:'."
)


def chain_of_thought(model, tokenizer, prompt: str, **gen_kwargs) -> str:
    return generate_text(model, tokenizer, prompt, system=COT_SYSTEM, **gen_kwargs)


def self_consistency(
    model,
    tokenizer,
    prompt: str,
    *,
    n_samples: int = 8,
    temperature: float = 0.7,
    top_p: float = 0.95,
    max_new_tokens: int = 512,
    logprob_tiebreak: bool = True,
) -> tuple[str, list[str]]:
    """Sample N CoT traces, majority-vote the extracted answers.

    Returns (voted_answer, all_traces). When multiple answers tie for the top
    vote count and `logprob_tiebreak=True`, pick the one whose traces have the
    highest average per-token logprob (model's confidence). Otherwise ties fall
    back to first-seen order.
    """
    traces: list[str] = []
    avg_logps: list[float] = []
    for _ in range(n_samples):
        text, lp = generate_text(
            model, tokenizer, prompt,
            system=COT_SYSTEM,
            max_new_tokens=max_new_tokens,
            do_sample=True, temperature=temperature, top_p=top_p,
            return_logprob=True,
        )
        traces.append(text)
        avg_logps.append(lp)

    answers = [extract_answer(t) for t in traces]
    counts = Counter(a for a in answers if a is not None)
    if not counts:
        return "", traces

    top_count = counts.most_common(1)[0][1]
    tied = [a for a, c in counts.items() if c == top_count]

    if len(tied) == 1 or not logprob_tiebreak:
        return counts.most_common(1)[0][0], traces

    # Tie-break: for each tied answer, average the avg-logprobs of its traces.
    best_ans, best_score = tied[0], -float("inf")
    for ans in tied:
        scores = [avg_logps[i] for i, a in enumerate(answers) if a == ans]
        mean = sum(scores) / len(scores)
        if mean > best_score:
            best_ans, best_score = ans, mean
    return best_ans, traces


REFINE_CRITIQUE_SYSTEM = (
    "You are a careful math checker. Given a problem and a candidate solution, "
    "identify any errors in reasoning or arithmetic. Be specific and brief. "
    "If the solution is fully correct, reply with exactly: NO ISSUES."
)

REFINE_REVISE_SYSTEM = (
    "You are a careful reasoner. Given a problem, a previous attempt, and a critique, "
    "produce a corrected solution. Think step by step inside <think>...</think> tags, "
    "then give the final answer on a new line starting with 'Answer:'."
)


def self_refinement(
    model,
    tokenizer,
    prompt: str,
    *,
    max_iters: int = 3,
    temperature: float = 0.7,
    top_p: float = 0.9,
    max_new_tokens: int = 512,
) -> tuple[str, list[dict]]:
    """Iterative draft → critique → revise with a single model.

    Stops when the critic says 'NO ISSUES', when the extracted answer is stable
    across a revision, or after `max_iters` critique/revise rounds.

    Returns (final_trace, history). `final_trace` contains an 'Answer:' line so
    `extract_answer` works on it. `history` is a list of per-round
    {'draft', 'critique', 'answer'} dicts for inspection.
    """
    draft = chain_of_thought(
        model, tokenizer, prompt,
        max_new_tokens=max_new_tokens,
        do_sample=True, temperature=temperature, top_p=top_p,
    )
    history: list[dict] = []
    prev_answer = extract_answer(draft)

    for _ in range(max_iters):
        critique_prompt = (
            f"Problem:\n{prompt}\n\n"
            f"Candidate solution:\n{draft}\n\n"
            "Find any errors. If the solution is fully correct, reply exactly: NO ISSUES."
        )
        critique = generate_text(
            model, tokenizer, critique_prompt,
            system=REFINE_CRITIQUE_SYSTEM,
            max_new_tokens=max_new_tokens,
            do_sample=True, temperature=temperature, top_p=top_p,
        )
        history.append({"draft": draft, "critique": critique, "answer": prev_answer})

        if "NO ISSUES" in critique.upper():
            break

        revise_prompt = (
            f"Problem:\n{prompt}\n\n"
            f"Previous attempt:\n{draft}\n\n"
            f"Critique:\n{critique}\n\n"
            "Produce a corrected solution."
        )
        revised = generate_text(
            model, tokenizer, revise_prompt,
            system=REFINE_REVISE_SYSTEM,
            max_new_tokens=max_new_tokens,
            do_sample=True, temperature=temperature, top_p=top_p,
        )
        new_answer = extract_answer(revised)
        draft = revised
        if new_answer is not None and new_answer == prev_answer:
            break
        prev_answer = new_answer

    return draft, history


# TODO: best_of_n    — sample N, score with a verifier/reward model, pick argmax
# TODO: tree_search  — branch at each step, prune by heuristic


# =====================================================================================
# Answer extraction + GSM8K eval
# =====================================================================================

_ANSWER_LINE = re.compile(r"(?i)answer\s*:\s*([^\n]+)")
_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def extract_answer(text: str) -> str | None:
    """Pull the final numeric answer out of a CoT trace.

    Prefer a line starting with 'Answer:'. Fall back to the last number in the text.
    Returns a canonical string (no commas, trailing '.0' stripped), or None.
    """
    m = _ANSWER_LINE.search(text)
    target = m.group(1) if m else text
    nums = _NUMBER.findall(target)
    if not nums:
        return None
    raw = nums[-1].replace(",", "")
    try:
        f = float(raw)
        return str(int(f)) if f.is_integer() else str(f)
    except ValueError:
        return None


def load_gsm8k(path: str | Path, limit: int | None = None) -> list[dict]:
    problems = []
    with open(path) as f:
        for line in f:
            problems.append(json.loads(line))
            if limit and len(problems) >= limit:
                break
    return problems


def evaluate(method_fn, model, tokenizer, problems: list[dict], *, verbose: bool = True) -> dict:
    """Run `method_fn(model, tokenizer, question) -> str` on each problem, score accuracy."""
    correct = 0
    per_item = []
    t0 = time.time()
    for i, p in enumerate(problems):
        out = method_fn(model, tokenizer, p["question"])
        pred = extract_answer(out)
        gold = str(p["final_answer"]).replace(",", "").strip()
        try:
            gold = str(int(float(gold))) if float(gold).is_integer() else str(float(gold))
        except ValueError:
            pass
        ok = (pred == gold)
        correct += int(ok)
        per_item.append({"id": p["item_id"], "pred": pred, "gold": gold, "ok": ok})
        if verbose:
            mark = "✓" if ok else "✗"
            print(f"  [{i+1:02d}/{len(problems)}] {mark} pred={pred!s:<10} gold={gold}")
    elapsed = time.time() - t0
    return {
        "n": len(problems),
        "correct": correct,
        "accuracy": correct / max(1, len(problems)),
        "elapsed_sec": elapsed,
        "per_item": per_item,
    }


# =====================================================================================
# CLI
# =====================================================================================

DEFAULT_GSM8K = "/workspace/eval_platform/data/datasets/gsm8k_subset.jsonl"


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    # ---- single-prompt mode ----
    one = sub.add_parser("one", help="run one prompt with a chosen method")
    one.add_argument("--model-dir", required=True)
    one.add_argument("--prompt", default="A farmer has 17 sheep, all but 9 run away. How many are left?")
    one.add_argument("--method", choices=["plain", "cot", "sc", "sr"], default="cot")
    one.add_argument("--n-samples", type=int, default=8, help="for self-consistency")
    one.add_argument("--max-iters", type=int, default=3, help="for self-refinement")
    one.add_argument("--max-new", type=int, default=512)
    one.add_argument("--temperature", type=float, default=0.7)
    one.add_argument("--top-p", type=float, default=0.9)
    one.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")

    # ---- eval mode ----
    ev = sub.add_parser("eval", help="evaluate a method on GSM8K")
    ev.add_argument("--model-dir", required=True)
    ev.add_argument("--data", default=DEFAULT_GSM8K)
    ev.add_argument("--limit", type=int, default=20)
    ev.add_argument("--method", choices=["plain", "cot", "sc", "sr"], default="cot")
    ev.add_argument("--n-samples", type=int, default=5)
    ev.add_argument("--max-iters", type=int, default=3, help="for self-refinement")
    ev.add_argument("--no-logprob-tiebreak", action="store_true",
                    help="for sc: disable logprob tie-breaker (first-seen wins)")
    ev.add_argument("--max-new", type=int, default=512)
    ev.add_argument("--temperature", type=float, default=0.7)
    ev.add_argument("--top-p", type=float, default=0.9)
    ev.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")

    args = p.parse_args()
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    model, tokenizer = load_model_and_tokenizer(args.model_dir, dtype=dtype)

    def method_fn(model, tokenizer, prompt):
        if args.method == "plain":
            return generate_text(
                model, tokenizer, prompt,
                max_new_tokens=args.max_new, temperature=args.temperature, top_p=args.top_p,
            )
        if args.method == "cot":
            return chain_of_thought(
                model, tokenizer, prompt,
                max_new_tokens=args.max_new, temperature=args.temperature, top_p=args.top_p,
            )
        if args.method == "sr":
            final, _ = self_refinement(
                model, tokenizer, prompt,
                max_iters=args.max_iters,
                max_new_tokens=args.max_new,
                temperature=args.temperature, top_p=args.top_p,
            )
            return final
        # self-consistency — return just the voted answer as "Answer: X"
        voted, _ = self_consistency(
            model, tokenizer, prompt,
            n_samples=args.n_samples,
            max_new_tokens=args.max_new,
            temperature=args.temperature, top_p=args.top_p,
            logprob_tiebreak=not getattr(args, "no_logprob_tiebreak", False),
        )
        return f"Answer: {voted}"

    if args.cmd == "one":
        print(method_fn(model, tokenizer, args.prompt))
        return

    # eval
    problems = load_gsm8k(args.data, limit=args.limit)
    print(f"Evaluating method={args.method} on {len(problems)} GSM8K problems "
          f"(n_samples={args.n_samples if args.method == 'sc' else 1})")
    result = evaluate(method_fn, model, tokenizer, problems)
    print(f"\nAccuracy: {result['correct']}/{result['n']} = {result['accuracy']:.1%}")
    print(f"Elapsed:  {result['elapsed_sec']:.1f}s  "
          f"({result['elapsed_sec']/result['n']:.1f}s/problem)")


if __name__ == "__main__":
    main()
