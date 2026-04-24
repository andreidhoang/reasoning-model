"""
Multi-GPU peak bandwidth measurement.

Measures:
1. NVLink / PCIe P2P bandwidth (device-to-device copy)
2. NCCL all-reduce peak bandwidth (saturated message size)
3. Host-to-device (H2D) and device-to-host (D2H) PCIe bandwidth

Usage (launched via torchrun)::

    torchrun --nproc_per_node=4 -m reasoning_model.bench.dist_peak
"""

from __future__ import annotations

import json
import time
from typing import Optional

import torch
import torch.distributed as dist


def _setup() -> tuple[int, int, torch.device]:
    if not dist.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend)
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    device = torch.device(f"cuda:{rank % torch.cuda.device_count()}") if torch.cuda.is_available() else torch.device("cpu")
    return rank, world_size, device


def measure_p2p_peak(src_device: int, dst_device: int, duration_s: float = 1.0) -> float:
    """Measure peak P2P copy bandwidth between two GPUs in GB/s."""
    if not torch.cuda.is_available():
        return 0.0
    n_elems = 64 * 1024 * 1024  # 256 MiB float32
    with torch.cuda.device(src_device):
        src = torch.empty(n_elems, dtype=torch.float32, device=f"cuda:{src_device}")
        src.normal_()
    with torch.cuda.device(dst_device):
        dst = torch.empty(n_elems, dtype=torch.float32, device=f"cuda:{dst_device}")

    # Warmup
    for _ in range(5):
        dst.copy_(src)
    torch.cuda.synchronize(src_device)
    torch.cuda.synchronize(dst_device)

    t0 = time.perf_counter()
    n_iters = 0
    while time.perf_counter() - t0 < duration_s:
        dst.copy_(src)
        n_iters += 1
    torch.cuda.synchronize(src_device)
    torch.cuda.synchronize(dst_device)
    elapsed = time.perf_counter() - t0

    bytes_moved = n_elems * 4 * n_iters
    return (bytes_moved / (1024 ** 3)) / elapsed


def measure_h2d_peak(device_id: int, duration_s: float = 1.0) -> float:
    """Measure host-to-device pinned-memory copy bandwidth."""
    if not torch.cuda.is_available():
        return 0.0
    n_elems = 64 * 1024 * 1024
    src = torch.empty(n_elems, dtype=torch.float32, pin_memory=True)
    src.normal_()
    dst = torch.empty(n_elems, dtype=torch.float32, device=f"cuda:{device_id}")

    for _ in range(5):
        dst.copy_(src)
    torch.cuda.synchronize(device_id)

    t0 = time.perf_counter()
    n_iters = 0
    while time.perf_counter() - t0 < duration_s:
        dst.copy_(src)
        n_iters += 1
    torch.cuda.synchronize(device_id)
    elapsed = time.perf_counter() - t0

    bytes_moved = n_elems * 4 * n_iters
    return (bytes_moved / (1024 ** 3)) / elapsed


def measure_nccl_allreduce_peak(world_size: int, rank: int, device: torch.device,
                                duration_s: float = 1.5) -> float:
    """Measure peak NCCL all-reduce bandwidth at a large message size."""
    if world_size <= 1:
        return 0.0
    # Use 128 MiB to saturate the link
    n_elems = 32 * 1024 * 1024
    tensor = torch.empty(n_elems, dtype=torch.float32, device=device)
    tensor.normal_()

    for _ in range(5):
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    if tensor.is_cuda:
        torch.cuda.synchronize(device)

    t0 = time.perf_counter()
    n_iters = 0
    while time.perf_counter() - t0 < duration_s:
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        n_iters += 1
    if tensor.is_cuda:
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0

    msg_size = n_elems * 4
    algo_bw = (msg_size / (1024 ** 3)) / (elapsed / n_iters)
    # Bus bandwidth for ring all-reduce
    bus_bw = algo_bw * 2.0 * (world_size - 1) / world_size
    return bus_bw


def run_dist_peak_suite() -> dict:
    rank, world_size, device = _setup()
    result: dict = {"rank": rank, "world_size": world_size}

    if rank == 0:
        # P2P bandwidth matrix (only rank 0 measures to avoid conflicts)
        if torch.cuda.is_available() and world_size > 1:
            ngpus = torch.cuda.device_count()
            p2p_matrix = {}
            for i in range(ngpus):
                for j in range(ngpus):
                    if i == j:
                        continue
                    try:
                        bw = measure_p2p_peak(i, j, duration_s=0.5)
                        p2p_matrix[f"{i}->{j}"] = round(bw, 2)
                    except Exception as e:
                        p2p_matrix[f"{i}->{j}"] = f"error:{e}"
            result["p2p_matrix_gb_s"] = p2p_matrix

        # H2D
        if torch.cuda.is_available():
            h2d = {}
            for i in range(torch.cuda.device_count()):
                h2d[f"gpu{i}"] = round(measure_h2d_peak(i, duration_s=0.5), 2)
            result["h2d_gb_s"] = h2d

    # NCCL all-reduce peak (all ranks participate)
    nccl_peak = measure_nccl_allreduce_peak(world_size, rank, device, duration_s=1.0)
    result["nccl_allreduce_peak_gb_s"] = round(nccl_peak, 2)

    return result


if __name__ == "__main__":
    r = run_dist_peak_suite()
    if dist.get_rank() == 0:
        print(json.dumps(r, indent=2))
    dist.destroy_process_group()
