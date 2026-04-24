"""Back-of-envelope estimator for GRPO training runs.

Prints the VRAM budget, effective tokens per step, and wall-clock estimate
for a given config — before you start a 6-hour run. Pure arithmetic, no
tensors allocated.

Usage:
    python -m reasoning_model.training.plan_run \\
        --params 0.85e9 --hidden 1024 --layers 24 \\
        --num-kv-heads 2 --head-dim 64 \\
        --prompt-batch 4 --group-size 8 \\
        --max-new-tokens 512 --avg-prompt 80 \\
        --inner-epochs 4 --micro-bsz 4 \\
        --total-steps 500 --gpu-tflops 28 --gpu-bw-gbps 768

Defaults match Qwen3.5-0.8B on an RTX A5000.
"""
from __future__ import annotations

import argparse


def fmt_gb(bytes_: float) -> str:
    return f"{bytes_ / 1e9:6.2f} GB"


def fmt_time(seconds: float) -> str:
    if seconds < 120:
        return f"{seconds:5.1f} s"
    if seconds < 7200:
        return f"{seconds / 60:5.1f} min"
    return f"{seconds / 3600:5.1f} h"


def plan(args: argparse.Namespace) -> None:
    P = args.params
    H = args.hidden
    L = args.layers
    num_kv = args.num_kv_heads
    head_dim = args.head_dim
    B_p, G = args.prompt_batch, args.group_size
    T_r = args.max_new_tokens
    T_p = args.avg_prompt
    mu = args.inner_epochs
    B_micro = args.micro_bsz
    N_steps = args.total_steps

    T_full = T_p + T_r
    B_roll = B_p * G

    print(f"=== Model: {P/1e9:.2f}B params, L={L}, H={H}, KV heads={num_kv}, head_dim={head_dim} ===")
    print(f"=== Rollout batch: B_p={B_p} × G={G} = {B_roll} sequences, T_full≈{T_full} ===\n")

    # ---------- VRAM ----------
    V_weights = 2 * P
    V_grads = 2 * P
    V_optim = 8 * P  # AdamW m + v in fp32
    V_ref = 2 * P
    V_static = V_weights + V_grads + V_optim + V_ref

    V_kv = B_roll * T_full * num_kv * head_dim * 2 * 2 * L  # K+V, bf16
    V_act = B_micro * T_full * H * L * 10  # α ≈ 10 bytes/elem rough

    # During training forward we briefly hold TWO (B_micro, T, V) fp32 tensors:
    # the logits upcast + the log_softmax output. This dwarfs `V_act` for
    # vocabularies like Qwen's V=152k. This was the real OOM cause in practice.
    V_logits_fp32 = B_micro * T_full * args.vocab_size * 4 * 2

    # If the ref forward is NOT microbatched, it holds the same tensors for
    # B_rollout instead of B_micro. Our trainer microbatches it — if yours
    # doesn't, this number is what you'd need.
    V_logits_ref_unbatched = B_roll * T_full * args.vocab_size * 4 * 2

    V_total = V_static + V_kv + V_act + V_logits_fp32

    print("VRAM budget")
    print("  weights (bf16)        ", fmt_gb(V_weights))
    print("  gradients (bf16)      ", fmt_gb(V_grads))
    print("  AdamW m+v (fp32)      ", fmt_gb(V_optim))
    print("  reference (bf16)      ", fmt_gb(V_ref))
    print("  --- static subtotal   ", fmt_gb(V_static))
    print("  rollout KV cache      ", fmt_gb(V_kv))
    print("  train activations     ", fmt_gb(V_act))
    print("  fp32 logits (train)   ", fmt_gb(V_logits_fp32), " <-- (B_micro, T, V) × 4 × 2, largest transient")
    print("  --- TOTAL             ", fmt_gb(V_total))
    print("  (ref full-batch alt.) ", fmt_gb(V_logits_ref_unbatched),
          " <-- peak if ref is NOT microbatched")
    if V_total > args.gpu_vram_gb * 1e9:
        print(f"  !!! EXCEEDS {args.gpu_vram_gb} GB budget !!!")
    else:
        head = args.gpu_vram_gb * 1e9 - V_total
        print(f"  headroom on {args.gpu_vram_gb} GB  {fmt_gb(head)}")
    print()

    # ---------- Tokens per step ----------
    tokens_resp = B_roll * T_r
    tokens_train = tokens_resp * mu  # response tokens × inner epochs
    print("Token accounting")
    print(f"  response tokens/step       {tokens_resp:>10,}")
    print(f"  × {mu} inner epochs          {tokens_train:>10,}  (actual gradient updates)")
    print(f"  × {N_steps} total steps       {tokens_train * N_steps:>10,}")
    print()

    # ---------- Wall-clock ----------
    tflops = args.gpu_tflops * 1e12
    bw_bps = args.gpu_bw_gbps * 1e9

    # Rollout: prefill + decode (memory-bandwidth bound)
    flops_prefill = 2 * B_roll * T_p * P
    t_prefill = flops_prefill / tflops

    # decode: each step reads full weights from HBM once
    t_decode_per_step = V_weights / bw_bps  # memory-bound lower bound
    t_decode = T_r * t_decode_per_step
    t_rollout = t_prefill + t_decode
    t_rollout_realistic = t_rollout * args.rollout_overhead

    # Training fwd+bwd
    flops_train_per_step = 6 * B_roll * T_r * P * mu  # 6 = 2(fwd) + 4(bwd)
    t_train = flops_train_per_step / tflops

    t_step_theory = t_rollout + t_train
    t_step_realistic = t_rollout_realistic + t_train * args.train_overhead
    t_total = t_step_realistic * N_steps

    print("Wall-clock estimate")
    print(f"  rollout (theor)            {fmt_time(t_rollout)}")
    print(f"  rollout (×{args.rollout_overhead:.1f} overhead)       {fmt_time(t_rollout_realistic)}")
    print(f"  train fwd+bwd (theor)      {fmt_time(t_train)}")
    print(f"  --- per-step (theor)       {fmt_time(t_step_theory)}")
    print(f"  --- per-step (realistic)   {fmt_time(t_step_realistic)}")
    print(f"  --- total ({N_steps} steps)    {fmt_time(t_total)}")
    print()

    print("Knobs to reduce cost (ordered by impact, cheapest first):")
    print("  - micro_bsz ÷ 2           → halves training activations only, same gradients")
    print("  - max_new_tokens ÷ 2      → ÷2 KV cache, ÷2 activations, ÷2 rollout+train time")
    print("  - group_size ÷ 2          → ÷2 rollout time, ÷2 samples per prompt (weaker signal)")
    print("  - inner_epochs ÷ 2        → ÷2 training time, less data efficiency")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", type=float, default=0.85e9)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--layers", type=int, default=24)
    ap.add_argument("--num-kv-heads", type=int, default=2)
    ap.add_argument("--head-dim", type=int, default=64)
    ap.add_argument("--vocab-size", type=int, default=151936)
    ap.add_argument("--prompt-batch", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--avg-prompt", type=int, default=80)
    ap.add_argument("--inner-epochs", type=int, default=4)
    ap.add_argument("--micro-bsz", type=int, default=4)
    ap.add_argument("--total-steps", type=int, default=500)
    ap.add_argument("--gpu-vram-gb", type=float, default=24.0, help="e.g. 24 for A5000, 80 for H100")
    ap.add_argument("--gpu-tflops", type=float, default=28.0, help="bf16 peak; A5000≈28, 3090≈36, H100≈989")
    ap.add_argument("--gpu-bw-gbps", type=float, default=768.0, help="HBM/GDDR bandwidth GB/s; A5000≈768, H100≈3350")
    ap.add_argument("--rollout-overhead", type=float, default=10.0, help="real/theoretical rollout ratio (no cuda-graphs)")
    ap.add_argument("--train-overhead", type=float, default=1.3)
    plan(ap.parse_args())


if __name__ == "__main__":
    main()
