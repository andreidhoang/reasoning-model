"""
Benchmark CLI for the reasoning_model architectures.

Usage:
    python -m reasoning_model.cli.bench qwen3.5 \
        --checkpoint /root/qwen3.5-0.8b --preset standard --json /tmp/q.json

    python -m reasoning_model.cli.bench gemma4 \
        --preset quick

    python -m reasoning_model.cli.bench qwen3.5 \
        --preset thorough --batch 1,4,16 --prompt-lens 256,2048

Custom sweep flags override the preset's axes.
"""

from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch

from reasoning_model.perf import benchmark, BenchmarkConfig, PRESETS


# =====================================================================================
# Model loaders — one for each architecture we want to benchmark.
# =====================================================================================

def load_qwen3_5(args) -> torch.nn.Module:
    if args.checkpoint:
        from reasoning_model.engine import load_pretrained
        dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
        return load_pretrained(args.checkpoint, dtype=dtype, device=args.device)
    # Otherwise build a fresh 0.8B from the preset config (random weights — fine for perf)
    from reasoning_model.configs import qwen35_0p8b
    from reasoning_model.models.qwen3_5 import Qwen3_5ForCausalLM
    cfg = qwen35_0p8b()
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    model = Qwen3_5ForCausalLM(cfg).to(dtype=dtype, device=args.device).eval()
    return model


def load_gemma4(args) -> torch.nn.Module:
    """Build the Gemma4 model from the standalone implementation in models/gemma4.py."""
    from reasoning_model.models import gemma4 as g
    # The Gemma4 file in this repo is a skeleton template. We try to instantiate the
    # smallest working class; if anything in the forward path is `...`, the bench will
    # fail at the first forward and we'll report a clean error.
    cfg_cls = g.Gemma4TextConfig
    model_cls = g.Gemma4ForCausalLM
    cfg = cfg_cls(
        vocab_size=128, hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        head_dim=16, global_head_dim=16, max_position_embeddings=512,
        layer_types=["full_attention", "full_attention"],
        rope_parameters={"full_attention": {"rope_type": "default", "rope_theta": 10000.0}},
        hidden_size_per_layer_input=0, pad_token_id=0, eos_token_id=1, bos_token_id=2,
    )
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    return model_cls(cfg).to(dtype=dtype, device=args.device).eval()


LOADERS = {
    "qwen3.5":  load_qwen3_5,
    "gemma4":   load_gemma4,
}


# =====================================================================================
# CLI
# =====================================================================================

def parse_int_list(s: str) -> list[int]:
    return [int(x) for x in s.split(",") if x.strip()]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=list(LOADERS), help="which architecture to benchmark")
    p.add_argument("--checkpoint", default=None, help="checkpoint dir (for qwen3.5; uses random weights if omitted)")
    p.add_argument("--preset", default="quick", choices=list(PRESETS),
                   help="benchmark preset; overridden by individual sweep flags below")
    p.add_argument("--prompt-lens", type=parse_int_list, default=None,
                   help="comma-sep prompt lengths, e.g. 128,1024")
    p.add_argument("--gen-lens", type=parse_int_list, default=None,
                   help="comma-sep generation lengths, e.g. 64,256")
    p.add_argument("--batch", type=parse_int_list, default=None,
                   help="comma-sep batch sizes, e.g. 1,4,16")
    p.add_argument("--n-trials", type=int, default=None)
    p.add_argument("--n-warmup", type=int, default=None)
    p.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--json", default=None, help="dump JSON report to this path")
    p.add_argument("--compile", choices=["none", "default", "reduce-overhead", "max-autotune"],
                   default="none",
                   help="Wrap model with torch.compile. 'default' = Triton kernel fusion. "
                        "'reduce-overhead' uses CUDA graphs (may conflict with our DynamicCache). "
                        "First call after compile is slow (~30-60s); use higher --n-warmup.")
    args = p.parse_args()

    cfg = PRESETS[args.preset]()
    if args.prompt_lens is not None:  cfg.prompt_lens = args.prompt_lens
    if args.gen_lens    is not None:  cfg.gen_lens    = args.gen_lens
    if args.batch       is not None:  cfg.batch_sizes = args.batch
    if args.n_trials    is not None:  cfg.n_trials    = args.n_trials
    if args.n_warmup    is not None:  cfg.n_warmup    = args.n_warmup
    cfg.device = args.device
    cfg.dtype  = args.dtype
    cfg.output_json_path = args.json

    print(f"[bench] loading {args.model} ...", file=sys.stderr)
    try:
        model = LOADERS[args.model](args)
    except Exception as e:
        print(f"[bench] FAILED to load {args.model}: {type(e).__name__}: {e}", file=sys.stderr)
        sys.exit(2)

    n = sum(p.numel() for p in model.parameters())
    print(f"[bench] {args.model} loaded — {n/1e9:.3f}B params, {args.dtype} on {args.device}",
          file=sys.stderr)

    if args.compile != "none":
        # Many cache-state branches → bump recompile limit so dynamo doesn't bail.
        torch._dynamo.config.recompile_limit = 64
        print(f"[bench] wrapping model with torch.compile(mode={args.compile!r}) — "
              f"first cell will be slow (~30-60s compile)", file=sys.stderr)
        model = torch.compile(model, mode=args.compile, fullgraph=False)

    try:
        benchmark(model, config=cfg)
    except Exception as e:
        # Graceful: report which cell broke without obscuring the traceback.
        import traceback
        print(f"\n[bench] benchmark raised {type(e).__name__}: {e}", file=sys.stderr)
        traceback.print_exc()
        sys.exit(3)


if __name__ == "__main__":
    main()
