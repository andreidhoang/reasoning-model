"""
Distributed inference benchmark (run via torchrun).

Measures strong scaling of tensor-parallel or pipeline-parallel inference.
Rank 0 aggregates timing and computes scaling efficiency.

Usage::

    torchrun --nproc_per_node=2 -m reasoning_model.bench.dist_inference_bench \
        --model-path /path/to/model --parallelism tp --preset quick
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Optional

import torch
import torch.distributed as dist
import torch.cuda

from reasoning_model.perf import BenchmarkConfig, benchmark as perf_benchmark
from reasoning_model.bench.peak import measure_peaks


def _setup() -> tuple[int, int, torch.device]:
    if not dist.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend)
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    device = torch.device(f"cuda:{rank % torch.cuda.device_count()}") if torch.cuda.is_available() else torch.device("cpu")
    return rank, world_size, device


def _get_preset(name: str) -> BenchmarkConfig:
    if name == "quick":
        return BenchmarkConfig(
            prompt_lens=[128], gen_lens=[64], batch_sizes=[1],
            n_warmup=1, n_trials=3, device="cuda", dtype="bfloat16", print_pretty=False,
        )
    elif name == "standard":
        return BenchmarkConfig(
            prompt_lens=[128, 1024], gen_lens=[64, 256], batch_sizes=[1, 4],
            n_warmup=2, n_trials=5, device="cuda", dtype="bfloat16", print_pretty=False,
        )
    else:
        return BenchmarkConfig(
            prompt_lens=[128], gen_lens=[64], batch_sizes=[1],
            n_warmup=1, n_trials=3, device="cuda", dtype="bfloat16", print_pretty=False,
        )


def run_tp_benchmark(model_path: str, preset: str, rank: int, world_size: int, device: torch.device) -> dict:
    """Tensor-parallel inference benchmark using ColumnParallel + RowPattern."""
    from reasoning_model.engine.distributed import TensorParallelInferenceEngine

    # Load model (each rank loads full model then we shard manually for benchmark)
    from reasoning_model.engine.loader import load_pretrained
    model = load_pretrained(model_path, device=device, dtype=torch.bfloat16)
    engine = TensorParallelInferenceEngine(model, rank, world_size, device)

    # Benchmark the TP MLP pattern directly (model-agnostic)
    hidden_size = getattr(model.config, "hidden_size", 64)
    intermediate_size = getattr(model.config, "intermediate_size", hidden_size * 4)
    seq_len = 128

    tp_ms = engine.benchmark_tp_pattern(hidden_size, intermediate_size, seq_len, n_iters=20)

    # Also run full-model single-GPU baseline on rank 0 for comparison
    single_ms = None
    if rank == 0 and world_size == 1:
        cfg = _get_preset(preset)
        t0 = time.time()
        report = perf_benchmark(model, config=cfg)
        single_ms = report.trials[0].decode_ms_per_token_p50 if report.trials else None

    result = {
        "parallelism": "tp",
        "world_size": world_size,
        "rank": rank,
        "tp_mlp_ms": round(tp_ms, 3),
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "single_decode_ms": single_ms,
    }
    return result


def run_pp_benchmark(model_path: str, preset: str, rank: int, world_size: int, device: torch.device) -> dict:
    """Pipeline-parallel inference benchmark."""
    from reasoning_model.engine.distributed import PipelineParallelInferenceEngine
    engine = PipelineParallelInferenceEngine.from_pretrained(
        model_path, n_stages=world_size, device=device, dtype=torch.bfloat16,
    )

    # Pipeline parallel decode is complex; for now we measure prefill latency
    # across the pipeline as a proxy for scaling behavior.
    cfg = _get_preset(preset)
    # Use minimal config for pipeline test
    import torch
    vocab_size = getattr(engine.model.config, "vocab_size", 128)
    ids = torch.randint(10, min(vocab_size, 50000), (1, 128), device=device)

    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    # Prefill forward (naive sequential pipeline)
    if engine.is_first_stage:
        emb = engine.model.get_input_embeddings()(ids)
        hidden = engine.forward_stage(emb)
        dist.send(hidden, dst=rank + 1)
    elif engine.is_last_stage:
        hidden_size = getattr(engine.model.config, "hidden_size", 64)
        hidden = torch.empty(1, ids.shape[1], hidden_size, dtype=torch.bfloat16, device=device)
        dist.recv(hidden, src=rank - 1)
        hidden = engine.forward_stage(hidden)
    else:
        hidden_size = getattr(engine.model.config, "hidden_size", 64)
        hidden = torch.empty(1, ids.shape[1], hidden_size, dtype=torch.bfloat16, device=device)
        dist.recv(hidden, src=rank - 1)
        hidden = engine.forward_stage(hidden)
        dist.send(hidden, dst=rank + 1)
    torch.cuda.synchronize(device)
    prefill_ms = (time.perf_counter() - t0) * 1000.0

    result = {
        "parallelism": "pp",
        "world_size": world_size,
        "rank": rank,
        "prefill_ms": round(prefill_ms, 3),
        "layers": f"{engine.stage_start}-{engine.stage_end}",
    }
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", required=True)
    p.add_argument("--parallelism", choices=["tp", "pp"], default="tp")
    p.add_argument("--preset", default="quick")
    args = p.parse_args()

    rank, world_size, device = _setup()

    if args.parallelism == "tp":
        result = run_tp_benchmark(args.model_path, args.preset, rank, world_size, device)
    else:
        result = run_pp_benchmark(args.model_path, args.preset, rank, world_size, device)

    # Gather results on rank 0
    if world_size > 1:
        gather_list = [None] * world_size if rank == 0 else None
        dist.gather_object(result, gather_list, dst=0)
        if rank == 0:
            final = {
                "success": True,
                "parallelism": args.parallelism,
                "world_size": world_size,
                "per_rank": gather_list,
            }
            print(json.dumps(final, indent=2))
    else:
        final = {"success": True, **result}
        print(json.dumps(final, indent=2))


if __name__ == "__main__":
    main()
