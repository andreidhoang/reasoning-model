"""
Dynamic hardware baseline measurement — architecture-aware edition.

Replaces the hard-coded ``GPU_SPECS`` table in ``perf.py`` with actual
measurements on *this* machine, using tensor sizes and durations that are
optimal for the detected GPU architecture (Hopper HBM3 vs Blackwell HBM3e
vs Ada GDDR6X vs Ampere GDDR6).

Usage::

    peaks = measure_peaks(device="cuda", dtype=torch.bfloat16)
    # peaks -> {"bandwidth_gb_s": 780.0, "compute_tflops": 210.0,
    #           "l2_bandwidth_gb_s": ..., "gpu_name": ..., "arch": ...}

The results are cached in ``bench/peak_cache_<gpu_name>.json`` so subsequent
runs reuse them unless ``force=True``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from typing import Optional

import torch


# Lazy import to avoid circular dependency at module load time
def _get_hw_config():
    from reasoning_model.bench import hw_config
    return hw_config


# =====================================================================================
# Measurement kernels
# =====================================================================================

def _measure_bandwidth_gb_s(device: torch.device, duration_s: float = 1.0,
                            tensor_mib: int = 256) -> float:
    """Measure achievable HBM bandwidth via large tensor copy.

    Parameters
    ----------
    tensor_mib:
        Size of the test tensor in MiB.  HBM3/HBM3e GPUs need 256-512 MiB to
        reach steady-state bandwidth; GDDR6X cards often saturate at 128 MiB.
    """
    elem_size = 4  # float32 for raw bandwidth (no tensor-core acceleration)
    n_elems = tensor_mib * 1024 * 1024 // elem_size

    # Cap at ~80 % of free memory to be safe
    if torch.cuda.is_available() and device.type == "cuda":
        free, total = torch.cuda.mem_get_info(device)
        max_bytes = int(free * 0.8)
        n_elems = min(n_elems, max_bytes // elem_size)
        n_elems = (n_elems // (1024 * 1024)) * (1024 * 1024)  # align to MiB

    if n_elems < 16 * 1024 * 1024:
        return 0.0  # too little memory to measure meaningfully (<64 MiB of float32)

    src = torch.empty(n_elems, dtype=torch.float32, device=device)
    dst = torch.empty(n_elems, dtype=torch.float32, device=device)
    # Touch memory to ensure allocation
    src.normal_()

    bytes_per_copy = src.numel() * src.element_size() + dst.numel() * dst.element_size()

    # Warmup
    for _ in range(5):
        dst.copy_(src)
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    # Timed loop
    t0 = time.perf_counter()
    n_iters = 0
    while time.perf_counter() - t0 < duration_s:
        dst.copy_(src)
        n_iters += 1
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0

    total_gb = (bytes_per_copy * n_iters) / (1024 ** 3)
    return total_gb / elapsed


def _measure_compute_tflops(device: torch.device, dtype: torch.dtype,
                            duration_s: float = 1.5,
                            m_min: int = 2048, m_max: int = 8192) -> float:
    """Measure achievable dense TFLOPS via large GEMM.

    Uses square-ish matrices sized to keep the GPU saturated. For bf16/fp16
    this exercises Tensor Cores; for fp32 it exercises CUDA cores.

    Parameters
    ----------
    m_min, m_max:
        Clamp the autotuned matrix dimension.  Hopper/Blackwell benefit from
        4096-16384 to fully saturate wgmma; Ada/Ampere are fine at 2048-8192.
    """
    # Autotune matrix size based on free memory
    if torch.cuda.is_available() and device.type == "cuda":
        free, _ = torch.cuda.mem_get_info(device)
        mem_budget = free * 0.30
        bytes_per_elem = dtype.itemsize
        m_max_mem = int(math.sqrt(mem_budget / (3 * bytes_per_elem)))
        m_max_mem = (m_max_mem // 256) * 256  # align for cuBLAS
        m = max(m_min, min(m_max_mem, m_max))
    else:
        m = m_min

    if m < 1024:
        return 0.0

    a = torch.empty(m, m, dtype=dtype, device=device)
    b = torch.empty(m, m, dtype=dtype, device=device)
    a.normal_()
    b.normal_()

    # Warmup (includes CUDA context / cuBLAS init)
    for _ in range(5):
        c = torch.matmul(a, b)
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    t0 = time.perf_counter()
    n_iters = 0
    while time.perf_counter() - t0 < duration_s:
        c = torch.matmul(a, b)
        n_iters += 1
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0

    # FLOPs per matmul: 2 * M * N * K = 2 * m^3
    flops_per_iter = 2.0 * (m ** 3)
    total_tflops = (flops_per_iter * n_iters) / 1e12
    return total_tflops / elapsed


def _measure_l2_bandwidth_gb_s(device: torch.device, duration_s: float = 0.8,
                               tensor_mib: int = 4) -> float:
    """Measure L2-cache bandwidth with small tiled copies."""
    n_elems = tensor_mib * 1024 * 1024 // 4  # float32
    src = torch.empty(n_elems, dtype=torch.float32, device=device)
    dst = torch.empty(n_elems, dtype=torch.float32, device=device)
    src.normal_()
    bytes_per_copy = src.numel() * 8  # src + dst

    for _ in range(10):
        dst.copy_(src)
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    t0 = time.perf_counter()
    n_iters = 0
    while time.perf_counter() - t0 < duration_s:
        dst.copy_(src)
        n_iters += 1
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0

    total_gb = (bytes_per_copy * n_iters) / (1024 ** 3)
    return total_gb / elapsed


# =====================================================================================
# Public API
# =====================================================================================

_CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bench")


def _cache_path(gpu_name: str) -> str:
    safe = gpu_name.replace(" ", "_").replace("/", "_")
    h = hashlib.md5(safe.encode()).hexdigest()[:8]
    return os.path.join(_CACHE_DIR, f"peak_cache_{safe}_{h}.json")


def measure_peaks(device: Optional[torch.device] = None,
                  dtype: Optional[torch.dtype] = None,
                  force: bool = False,
                  timeout_s: float = 15.0) -> dict:
    """Measure and return hardware peak capabilities.

    Returns a dict with keys:
        - ``bandwidth_gb_s``: achievable HBM bandwidth (float32 copy)
        - ``compute_tflops``: achievable dense GEMM TFLOPS in ``dtype``
        - ``l2_bandwidth_gb_s``: achievable L2 bandwidth
        - ``gpu_name``: name from torch.cuda.get_device_name
        - ``dtype``: string representation of the compute dtype tested
        - ``arch``: architecture family string (hopper, blackwell, etc.)
        - ``sm_version``: e.g. "sm_90"
        - ``memory_type``: HBM3, GDDR6X, etc.

    The measurement is cached per GPU name. Set ``force=True`` to re-measure.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dtype is None:
        dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float32

    hw_cfg = _get_hw_config()
    gpu = hw_cfg.detect_gpu(device.index or 0) if device.type == "cuda" else None
    gpu_name = gpu.name if gpu else "cpu"
    cache_file = _cache_path(gpu_name)

    if not force and os.path.exists(cache_file):
        try:
            with open(cache_file) as f:
                cached = json.load(f)
            if cached.get("gpu_name") == gpu_name and cached.get("dtype") == str(dtype):
                return cached
        except Exception:
            pass  # corrupted cache, remeasure

    if device.type == "cpu":
        result = {
            "bandwidth_gb_s": 0.0,
            "compute_tflops": 0.0,
            "l2_bandwidth_gb_s": 0.0,
            "gpu_name": gpu_name,
            "dtype": str(dtype),
            "arch": "cpu",
            "sm_version": "",
            "memory_type": "system_ram",
        }
        os.makedirs(_CACHE_DIR, exist_ok=True)
        with open(cache_file, "w") as f:
            json.dump(result, f, indent=2)
        return result

    # Architecture-aware tuning
    tuning = hw_cfg.get_bench_tuning(gpu) if gpu else hw_cfg.BenchTuning()

    # Actual measurement with overall timeout guard
    t_start = time.perf_counter()
    bandwidth = _measure_bandwidth_gb_s(
        device,
        duration_s=min(tuning.bw_duration_s, timeout_s * 0.2),
        tensor_mib=tuning.bw_tensor_mib,
    )
    compute = _measure_compute_tflops(
        device, dtype,
        duration_s=min(tuning.gemm_duration_s, timeout_s * 0.3),
        m_min=tuning.gemm_m_min,
        m_max=tuning.gemm_m_max,
    )
    l2_bw = _measure_l2_bandwidth_gb_s(
        device,
        duration_s=min(tuning.l2_duration_s, timeout_s * 0.15),
        tensor_mib=tuning.l2_tensor_mib,
    )

    result = {
        "bandwidth_gb_s": round(bandwidth, 2),
        "compute_tflops": round(compute, 2),
        "l2_bandwidth_gb_s": round(l2_bw, 2),
        "gpu_name": gpu_name,
        "dtype": str(dtype),
        "arch": gpu.family.value if gpu else "unknown",
        "sm_version": gpu.sm_version if gpu else "",
        "memory_type": gpu.memory_type if gpu else "unknown",
    }

    os.makedirs(_CACHE_DIR, exist_ok=True)
    with open(cache_file, "w") as f:
        json.dump(result, f, indent=2)

    return result


def get_measured_peaks(device: Optional[torch.device] = None,
                       dtype: Optional[torch.dtype] = None) -> dict:
    """Return cached peaks if available, otherwise measure them."""
    return measure_peaks(device=device, dtype=dtype, force=False)


def peak_for_utilization(device: Optional[torch.device] = None,
                         dtype: Optional[torch.dtype] = None) -> tuple[float, float, str]:
    """Return (compute_tflops, bandwidth_gb_s, gpu_name) for perf.py utilization math.

    This is a drop-in replacement for ``perf.gpu_peak()``.
    """
    peaks = get_measured_peaks(device=device, dtype=dtype)
    return (
        peaks.get("compute_tflops") or 0.0,
        peaks.get("bandwidth_gb_s") or 0.0,
        peaks.get("gpu_name", "unknown"),
    )
