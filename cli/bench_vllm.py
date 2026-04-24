"""
Head-to-head benchmark: vLLM vs `Qwen3_5InferenceEngine` on the same checkpoint.

Both engines load the same weights from `--checkpoint`. Only the runtime differs:
    - vLLM     uses its own implementation of Qwen3.5 (vllm/model_executor/models/qwen3_5.py)
                + PagedAttention + CUDA graphs + flashinfer kernels
    - Ours     uses reasoning_model.engine.Qwen3_5InferenceEngine + torch.compile

Usage:
    python -m reasoning_model.cli.bench_vllm \
        --checkpoint /root/qwen3.5-0.8b \
        --max-tokens 128 \
        --batches 1 8

Notes:
    - vLLM uses `spawn` multiprocessing → all heavy code MUST live under
      `if __name__ == "__main__":` (Python's spawn re-imports the module).
    - We free vLLM's GPU memory before loading our engine so they don't OOM.
    - First call to each engine includes compile/warmup time and is excluded.
"""

from __future__ import annotations

import argparse
import gc
import os
import sys
import time

# Quiet vLLM's verbose logging
os.environ.setdefault("VLLM_LOGGING_LEVEL", "WARNING")


# =====================================================================================
# vLLM side
# =====================================================================================

def bench_vllm(checkpoint: str, prompts_b1, prompts_bN, max_tokens: int, big_batch: int):
    from vllm import LLM, SamplingParams
    import torch

    print(f"\n[vllm] loading {checkpoint} ...")
    t0 = time.time()
    llm = LLM(
        model=checkpoint,
        dtype="bfloat16",
        gpu_memory_utilization=0.5,    # leave room for our engine
        max_model_len=2048,
        enforce_eager=False,
        disable_log_stats=True,
    )
    print(f"[vllm] loaded in {time.time() - t0:.1f}s (incl. CUDA-graph capture)")

    params = SamplingParams(temperature=0.0, max_tokens=max_tokens, ignore_eos=True)

    # Warmup
    _ = llm.generate(prompts_b1, params, use_tqdm=False)

    # B=1 timed
    torch.cuda.synchronize()
    t0 = time.time()
    out = llm.generate(prompts_b1, params, use_tqdm=False)
    torch.cuda.synchronize()
    elapsed = time.time() - t0
    n_tok = len(out[0].outputs[0].token_ids)
    b1_tps = n_tok / elapsed
    print(f"[vllm B=1] {n_tok} tokens in {elapsed:.2f}s = {b1_tps:.1f} tok/s")

    # B=N concurrent
    torch.cuda.synchronize()
    t0 = time.time()
    out = llm.generate(prompts_bN, params, use_tqdm=False)
    torch.cuda.synchronize()
    elapsed = time.time() - t0
    total_tok = sum(len(o.outputs[0].token_ids) for o in out)
    bN_tps = total_tok / elapsed
    print(f"[vllm B={big_batch}] {total_tok} tokens in {elapsed:.2f}s = {bN_tps:.1f} agg ({bN_tps/big_batch:.1f}/req)")

    # Free GPU memory before loading our engine
    del llm
    gc.collect()
    torch.cuda.empty_cache()
    return b1_tps, bN_tps


# =====================================================================================
# Ours side
# =====================================================================================

def bench_ours(checkpoint: str, prompts_b1, prompts_bN, max_tokens: int, big_batch: int,
               compile_mode: str | None):
    import torch
    from reasoning_model import Qwen3_5InferenceEngine

    print(f"\n[ours] loading {checkpoint} (compile_mode={compile_mode!r}) ...")
    t0 = time.time()
    eng = Qwen3_5InferenceEngine.from_pretrained(
        checkpoint,
        compile_mode=compile_mode,
        dtype=torch.bfloat16,
        device="cuda",
    )
    print(f"[ours] loaded in {time.time() - t0:.1f}s (compile is lazy)")

    prompt_len = len(eng.tokenizer.encode(prompts_b1[0]).ids)

    # Warmup B=1 (compile fires here)
    print("[ours] warmup B=1 ...")
    t0 = time.time()
    for _ in range(2):
        _ = eng.generate(prompts_b1, max_new_tokens=20, do_sample=False)
    print(f"[ours] B=1 warmup: {time.time() - t0:.1f}s")

    # B=1 timed
    torch.cuda.synchronize()
    t0 = time.time()
    out = eng.generate(prompts_b1, max_new_tokens=max_tokens, do_sample=False)
    torch.cuda.synchronize()
    elapsed = time.time() - t0
    n_tok = out["sequences"].size(1) - prompt_len
    b1_tps = n_tok / elapsed
    print(f"[ours B=1] {n_tok} tokens in {elapsed:.2f}s = {b1_tps:.1f} tok/s")

    # Warmup B=N
    print(f"[ours] warmup B={big_batch} (recompile for new batch shape) ...")
    t0 = time.time()
    _ = eng.generate(prompts_bN, max_new_tokens=20, do_sample=False)
    print(f"[ours] B={big_batch} warmup: {time.time() - t0:.1f}s")

    # B=N timed
    torch.cuda.synchronize()
    t0 = time.time()
    out = eng.generate(prompts_bN, max_new_tokens=max_tokens, do_sample=False)
    torch.cuda.synchronize()
    elapsed = time.time() - t0
    total_tok = (out["sequences"].size(1) - prompt_len) * big_batch
    bN_tps = total_tok / elapsed
    print(f"[ours B={big_batch}] {total_tok} tokens in {elapsed:.2f}s = {bN_tps:.1f} agg ({bN_tps/big_batch:.1f}/req)")

    return b1_tps, bN_tps


# =====================================================================================
# Pretty-print
# =====================================================================================

def print_table(big_batch, vllm_b1, vllm_bN, ours_b1, ours_bN):
    bar = "=" * 70
    print()
    print(bar)
    print(f"  {'':<14} {'vLLM':>12} {'Ours':>16} {'vLLM advantage':>16}")
    print("-" * 70)
    print(f"  B=1            {vllm_b1:>12.1f} {ours_b1:>16.1f} {vllm_b1 / ours_b1:>15.2f}×")
    print(f"  B={big_batch} aggregate  {vllm_bN:>12.1f} {ours_bN:>16.1f} {vllm_bN / ours_bN:>15.2f}×")
    print(f"  B={big_batch} per-req    {vllm_bN / big_batch:>12.1f} {ours_bN / big_batch:>16.1f} {(vllm_bN / big_batch) / (ours_bN / big_batch):>15.2f}×")
    print(bar)


# =====================================================================================
# Main
# =====================================================================================

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="/root/qwen3.5-0.8b",
                   help="HF-style checkpoint dir (config.json + safetensors + tokenizer.json)")
    p.add_argument("--prompt", default="The capital of Vietnam is",
                   help="Single prompt used for all measurements")
    p.add_argument("--max-tokens", type=int, default=128,
                   help="Tokens generated per request")
    p.add_argument("--big-batch", type=int, default=8,
                   help="Concurrent batch size for the second measurement")
    p.add_argument("--compile-mode", default="default",
                   choices=["none", "default", "reduce-overhead", "max-autotune"],
                   help="torch.compile mode for our engine. 'none' = eager")
    p.add_argument("--skip-vllm", action="store_true",
                   help="Run only the 'ours' side (e.g. when vLLM not installed)")
    p.add_argument("--skip-ours", action="store_true",
                   help="Run only the vLLM side")
    args = p.parse_args()

    prompts_b1 = [args.prompt]
    prompts_bN = [args.prompt] * args.big_batch
    cm = None if args.compile_mode == "none" else args.compile_mode

    vllm_b1 = vllm_bN = ours_b1 = ours_bN = None

    if not args.skip_vllm:
        try:
            vllm_b1, vllm_bN = bench_vllm(args.checkpoint, prompts_b1, prompts_bN,
                                          args.max_tokens, args.big_batch)
        except ImportError:
            print("[vllm] not installed; skipping. (pip install vllm)", file=sys.stderr)

    if not args.skip_ours:
        ours_b1, ours_bN = bench_ours(args.checkpoint, prompts_b1, prompts_bN,
                                       args.max_tokens, args.big_batch, cm)

    if vllm_b1 is not None and ours_b1 is not None:
        print_table(args.big_batch, vllm_b1, vllm_bN, ours_b1, ours_bN)


# vLLM uses spawn multiprocessing → must guard top-level code
if __name__ == "__main__":
    main()
