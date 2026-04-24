"""
NCCL communication micro-benchmarks.

Measures all-reduce, all-gather, reduce-scatter, broadcast, and p2p bandwidth
vs message size. These are the building-block metrics for understanding
distributed training and inference scalability.

Usage (launched via torchrun)::

    torchrun --nproc_per_node=4 -m reasoning_model.bench.dist_comm

Output (written by rank 0):
    {
      "world_size": 4,
      "backend": "nccl",
      "all_reduce": [
        {"msg_size_bytes": 1048576, "latency_ms": 0.12, "algo_bw_gb_s": 8.5, "bus_bw_gb_s": 12.7},
        ...
      ],
      ...
    }
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from typing import Optional

import torch
import torch.distributed as dist
import torch.cuda


# =====================================================================================
# Init
# =====================================================================================

def _setup() -> tuple[int, int, torch.device]:
    if not dist.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend)
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    device = torch.device(f"cuda:{rank % torch.cuda.device_count()}") if torch.cuda.is_available() else torch.device("cpu")
    return rank, world_size, device


# =====================================================================================
# Bandwidth math
# =====================================================================================

def _algo_bw_gb_s(msg_size_bytes: int, elapsed_ms: float) -> float:
    """Algorithm bandwidth = bytes / time."""
    if elapsed_ms <= 0:
        return 0.0
    return (msg_size_bytes / (1024 ** 3)) / (elapsed_ms / 1000.0)


def _allreduce_bus_bw(algo_bw_gb_s: float, world_size: int) -> float:
    """Bus bandwidth for ring all-reduce = algo_bw * 2*(n-1)/n."""
    if world_size <= 1:
        return algo_bw_gb_s
    return algo_bw_gb_s * 2.0 * (world_size - 1) / world_size


def _allgather_bus_bw(algo_bw_gb_s: float, world_size: int) -> float:
    """Bus bandwidth for ring all-gather = algo_bw * (n-1)/n."""
    if world_size <= 1:
        return algo_bw_gb_s
    return algo_bw_gb_s * (world_size - 1) / world_size


# =====================================================================================
# Kernels
# =====================================================================================

def _warmup(tensor: torch.Tensor, op_fn, n: int = 5):
    for _ in range(n):
        op_fn(tensor)
    if tensor.is_cuda:
        torch.cuda.synchronize(tensor.device)


def benchmark_all_reduce(msg_sizes: list[int], n_iters: int = 20, n_warmup: int = 5,
                         device: torch.device | None = None) -> list[dict]:
    rank, world_size, dev = _setup()
    device = device or dev
    results = []
    for size in msg_sizes:
        tensor = torch.empty(size // 4, dtype=torch.float32, device=device)
        tensor.normal_()

        def op(t):
            dist.all_reduce(t, op=dist.ReduceOp.SUM)

        _warmup(tensor, op, n_warmup)

        if tensor.is_cuda:
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(n_iters):
            op(tensor)
        if tensor.is_cuda:
            torch.cuda.synchronize(device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / n_iters

        algo = _algo_bw_gb_s(size, elapsed_ms)
        bus = _allreduce_bus_bw(algo, world_size)
        results.append({
            "msg_size_bytes": size,
            "latency_ms": round(elapsed_ms, 4),
            "algo_bw_gb_s": round(algo, 2),
            "bus_bw_gb_s": round(bus, 2),
        })
    return results


def benchmark_all_gather(msg_sizes: list[int], n_iters: int = 20, n_warmup: int = 5,
                         device: torch.device | None = None) -> list[dict]:
    rank, world_size, dev = _setup()
    device = device or dev
    results = []
    for size in msg_sizes:
        send = torch.empty(size // 4, dtype=torch.float32, device=device)
        send.normal_()
        recv_list = [torch.empty_like(send) for _ in range(world_size)]

        def op():
            dist.all_gather(recv_list, send)

        for _ in range(n_warmup):
            op()
        if send.is_cuda:
            torch.cuda.synchronize(device)

        t0 = time.perf_counter()
        for _ in range(n_iters):
            op()
        if send.is_cuda:
            torch.cuda.synchronize(device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / n_iters

        algo = _algo_bw_gb_s(size, elapsed_ms)
        bus = _allgather_bus_bw(algo, world_size)
        results.append({
            "msg_size_bytes": size,
            "latency_ms": round(elapsed_ms, 4),
            "algo_bw_gb_s": round(algo, 2),
            "bus_bw_gb_s": round(bus, 2),
        })
    return results


def benchmark_reduce_scatter(msg_sizes: list[int], n_iters: int = 20, n_warmup: int = 5,
                             device: torch.device | None = None) -> list[dict]:
    rank, world_size, dev = _setup()
    device = device or dev
    results = []
    for size in msg_sizes:
        send = torch.empty(size // 4, dtype=torch.float32, device=device)
        send.normal_()
        recv = torch.empty(size // 4 // world_size, dtype=torch.float32, device=device)

        def op():
            dist.reduce_scatter(recv, [send], op=dist.ReduceOp.SUM)

        for _ in range(n_warmup):
            op()
        if send.is_cuda:
            torch.cuda.synchronize(device)

        t0 = time.perf_counter()
        for _ in range(n_iters):
            op()
        if send.is_cuda:
            torch.cuda.synchronize(device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / n_iters

        algo = _algo_bw_gb_s(size, elapsed_ms)
        bus = _allreduce_bus_bw(algo, world_size)  # same factor as all-reduce
        results.append({
            "msg_size_bytes": size,
            "latency_ms": round(elapsed_ms, 4),
            "algo_bw_gb_s": round(algo, 2),
            "bus_bw_gb_s": round(bus, 2),
        })
    return results


def benchmark_p2p(msg_sizes: list[int], n_iters: int = 50, n_warmup: int = 10,
                  device: torch.device | None = None) -> list[dict]:
    """Point-to-point bandwidth between rank 0 and rank 1."""
    rank, world_size, dev = _setup()
    device = device or dev
    if world_size < 2:
        return []
    results = []
    for size in msg_sizes:
        send = torch.empty(size // 4, dtype=torch.float32, device=device)
        recv = torch.empty_like(send)
        send.normal_()

        for _ in range(n_warmup):
            if rank == 0:
                dist.send(send, dst=1)
                dist.recv(recv, src=1)
            elif rank == 1:
                dist.recv(recv, src=0)
                dist.send(send, dst=0)
        if send.is_cuda:
            torch.cuda.synchronize(device)

        t0 = time.perf_counter()
        for _ in range(n_iters):
            if rank == 0:
                dist.send(send, dst=1)
                dist.recv(recv, src=1)
            elif rank == 1:
                dist.recv(recv, src=0)
                dist.send(send, dst=0)
        if send.is_cuda:
            torch.cuda.synchronize(device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / n_iters

        # Bidirectional bandwidth: 2 * size / time
        bw = (2.0 * size / (1024 ** 3)) / (elapsed_ms / 1000.0)
        results.append({
            "msg_size_bytes": size,
            "latency_ms": round(elapsed_ms, 4),
            "bidir_bw_gb_s": round(bw, 2),
        })
    return results


# =====================================================================================
# Main entry point (used by dist_runner / CLI)
# =====================================================================================

def run_comm_suite(msg_sizes: Optional[list[int]] = None) -> dict:
    rank, world_size, device = _setup()
    if msg_sizes is None:
        # Log-spaced sizes from 1 KiB to 256 MiB
        msg_sizes = [int(1024 * (2 ** (i / 2))) for i in range(20)]
        msg_sizes = sorted(set(s for s in msg_sizes if s <= 256 * 1024 * 1024))

    if rank == 0:
        print(f"[dist_comm] world_size={world_size} backend={dist.get_backend()} device={device}")

    results = {
        "world_size": world_size,
        "backend": dist.get_backend(),
        "device": str(device),
        "all_reduce": benchmark_all_reduce(msg_sizes, device=device),
        "all_gather": benchmark_all_gather(msg_sizes, device=device),
        "reduce_scatter": benchmark_reduce_scatter(msg_sizes, device=device),
        "p2p": benchmark_p2p(msg_sizes, device=device),
    }
    return results


if __name__ == "__main__":
    results = run_comm_suite()
    if dist.get_rank() == 0:
        print(json.dumps(results, indent=2))
    dist.destroy_process_group()
