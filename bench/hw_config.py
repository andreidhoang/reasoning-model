"""
Hardware Architecture Detection & Configuration for reasoning_model benchmarking.

Adapts the DeepWiki AI Performance Engineering architecture-config pattern to the
reasoning_model inference stack, with first-class support for:

  Datacenter:
    • NVIDIA H100  (Hopper,  SM 9.0, HBM3,   4th-gen Tensor Cores)
    • NVIDIA H200  (Hopper,  SM 9.0, HBM3e,  4th-gen Tensor Cores,  >H100 mem BW)
    • NVIDIA B200  (Blackwell, SM10.0, HBM3e, 5th-gen Tensor Cores, FP4/FP8)
    • NVIDIA GB200 (Blackwell, SM10.0, HBM3e, Grace CPU coherence)

  Consumer:
    • RTX 4090     (Ada,     SM 8.9, GDDR6X, 3rd-gen Tensor Cores)
    • RTX 5090     (Blackwell, SM12.0/12.1, GDDR7, 5th-gen Tensor Cores)
    • RTX 3090/3090 Ti (Ampere, SM 8.6, GDDR6X, 2nd-gen Tensor Cores)

The module provides three capabilities:

1. Detection  — identify architecture family, compute capability, and SKU from
                torch.cuda properties + nvidia-smi name strings.
2. Specs      — return theoretical peaks (TFLOPS, GB/s) and capability flags
                (FP8, FP4, TMA, CUDA graphs, async copy).
3. Configuration — apply PyTorch Inductor / Triton / CUDA environment settings
                   that are optimal for the detected GPU.

Usage::

    from reasoning_model.bench.hw_config import detect_gpu, configure_pytorch
    gpu = detect_gpu()
    print(gpu.arch, gpu.compute_capability, gpu.peak_bf16_tflops)
    configure_pytorch(gpu)   # sets torch._inductor.config, env vars, etc.
"""

from __future__ import annotations

import enum
import os
import re
import sys
import warnings
from dataclasses import dataclass, field
from typing import Any, Optional

import torch


# =====================================================================================
# Architecture taxonomy
# =====================================================================================

class ArchFamily(enum.Enum):
    """High-level architecture family."""
    AMPERE = "ampere"               # SM 8.0 – 8.7  (A100, RTX 30-series)
    ADA_LOVELACE = "ada_lovelace"   # SM 8.9       (RTX 40-series, L40/L4)
    HOPPER = "hopper"               # SM 9.0       (H100, H200)
    BLACKWELL = "blackwell"         # SM10.0       (B200, B100 datacenter)
    BLACKWELL_ULTRA = "blackwell_ultra"  # SM10.3  (future B300)
    GRACE_BLACKWELL = "grace_blackwell"  # SM12.1  (GB10/GB20 consumer/server)
    UNKNOWN = "unknown"


# =====================================================================================
# Capability flags
# =====================================================================================

@dataclass(frozen=True)
class GPUCapabilities:
    """Boolean capability flags for a GPU architecture."""
    fp8: bool = False               # E4M3/E5M2 tensor-core FP8
    fp4: bool = False               # FP4 NVFP4 (Blackwell+)
    bf16: bool = True               # All GPUs we care about support bf16
    tf32: bool = True               # All Ampere+ support TF32
    int8_tc: bool = True            # INT8 tensor core (all Ampere+)
    tma: bool = False               # Tensor Memory Accelerator (Hopper+)
    wgmma: bool = False             # Warp-group MMA (Hopper+)
    cuda_graphs: bool = True        # CUDA graphs (Pascal+, universally available)
    cudagraph_trees: bool = True    # torch.compile cudagraph trees (2.1+)
    async_copy: bool = False        # cp.async (Ampere+ but Hopper has best version)
    persistent_cache: bool = False  # Persistent L2 cache (Hopper+)
    nvlink4: bool = False           # NVLink 4 (Hopper+)
    nvlink5: bool = False           # NVLink 5 (Blackwell+)
    pcie5: bool = False             # PCIe 5.0 (some Hopper/Blackwell)
    multi_instance_gpu: bool = False  # MIG (A100/H100/H200)


# =====================================================================================
# SKU database
# =====================================================================================

@dataclass(frozen=True)
class SKUSpec:
    """Known specifications for a single GPU SKU.

    Theoretical peaks are from NVIDIA datasheets (dense, no sparsity).
    Measured peaks are populated at runtime by ``peak.py``.
    """
    name: str                       # nvidia-smi product name (or regex fragment)
    family: ArchFamily
    compute_capability: tuple[int, int]  # (major, minor)
    memory_type: str                # "HBM2e" | "HBM3" | "HBM3e" | "GDDR6" | "GDDR6X" | "GDDR7" | "LPDDR5X"
    memory_bw_gbps: float           # Theoretical pin bandwidth (GB/s)
    peak_bf16_tflops: float         # Dense bf16 tensor-core TFLOPS
    peak_fp16_tflops: float         # Dense fp16 tensor-core TFLOPS
    peak_fp32_tflops: float         # Dense fp32 TFLOPS (CUDA cores)
    peak_fp8_tflops: Optional[float] = None   # Dense fp8 tensor-core
    peak_fp4_tflops: Optional[float] = None   # Dense fp4 tensor-core (Blackwell)
    l2_cache_mb: float = 0.0
    tdp_w: int = 0
    capabilities: GPUCapabilities = field(default_factory=GPUCapabilities)


# -----------------------------------------------------------------------------
# Canonical SKU table — theoretical specs from NVIDIA datasheets (dense)
# -----------------------------------------------------------------------------
_SKU_TABLE: list[SKUSpec] = [
    # ---- Hopper -----------------------------------------------------------
    SKUSpec(
        name="NVIDIA H100 80GB HBM3",
        family=ArchFamily.HOPPER,
        compute_capability=(9, 0),
        memory_type="HBM3",
        memory_bw_gbps=3350.0,
        peak_bf16_tflops=989.0,
        peak_fp16_tflops=989.0,
        peak_fp32_tflops=67.0,
        peak_fp8_tflops=1979.0,
        l2_cache_mb=50.0,
        tdp_w=700,
        capabilities=GPUCapabilities(
            fp8=True, tma=True, wgmma=True, async_copy=True,
            persistent_cache=True, nvlink4=True, multi_instance_gpu=True,
        ),
    ),
    SKUSpec(
        name="NVIDIA H100 PCIe",
        family=ArchFamily.HOPPER,
        compute_capability=(9, 0),
        memory_type="HBM2e",
        memory_bw_gbps=2039.0,
        peak_bf16_tflops=756.0,
        peak_fp16_tflops=756.0,
        peak_fp32_tflops=51.0,
        peak_fp8_tflops=1513.0,
        l2_cache_mb=50.0,
        tdp_w=350,
        capabilities=GPUCapabilities(
            fp8=True, tma=True, wgmma=True, async_copy=True,
            persistent_cache=True, pcie5=True, multi_instance_gpu=True,
        ),
    ),
    SKUSpec(
        name="NVIDIA H200",
        family=ArchFamily.HOPPER,
        compute_capability=(9, 0),
        memory_type="HBM3e",
        memory_bw_gbps=4800.0,
        peak_bf16_tflops=989.0,
        peak_fp16_tflops=989.0,
        peak_fp32_tflops=67.0,
        peak_fp8_tflops=1979.0,
        l2_cache_mb=50.0,
        tdp_w=700,
        capabilities=GPUCapabilities(
            fp8=True, tma=True, wgmma=True, async_copy=True,
            persistent_cache=True, nvlink4=True, multi_instance_gpu=True,
        ),
    ),
    # ---- Blackwell datacenter ---------------------------------------------
    SKUSpec(
        name="NVIDIA B200",
        family=ArchFamily.BLACKWELL,
        compute_capability=(10, 0),
        memory_type="HBM3e",
        memory_bw_gbps=8000.0,
        peak_bf16_tflops=2250.0,
        peak_fp16_tflops=2250.0,
        peak_fp32_tflops=150.0,  # ~80 SMs * 2 FMA * 2 warp * 1GHz (approx)
        peak_fp8_tflops=4500.0,
        peak_fp4_tflops=9000.0,
        l2_cache_mb=128.0,
        tdp_w=1000,
        capabilities=GPUCapabilities(
            fp8=True, fp4=True, tma=True, wgmma=True, async_copy=True,
            persistent_cache=True, nvlink5=True, multi_instance_gpu=True,
        ),
    ),
    SKUSpec(
        name="NVIDIA GB200",
        family=ArchFamily.BLACKWELL,
        compute_capability=(10, 0),
        memory_type="HBM3e",
        memory_bw_gbps=8000.0,
        peak_bf16_tflops=2500.0,
        peak_fp16_tflops=2500.0,
        peak_fp32_tflops=167.0,
        peak_fp8_tflops=5000.0,
        peak_fp4_tflops=10000.0,
        l2_cache_mb=128.0,
        tdp_w=1200,
        capabilities=GPUCapabilities(
            fp8=True, fp4=True, tma=True, wgmma=True, async_copy=True,
            persistent_cache=True, nvlink5=True,
        ),
    ),
    # ---- Ada Lovelace -----------------------------------------------------
    SKUSpec(
        name="NVIDIA GeForce RTX 4090",
        family=ArchFamily.ADA_LOVELACE,
        compute_capability=(8, 9),
        memory_type="GDDR6X",
        memory_bw_gbps=1008.0,
        peak_bf16_tflops=165.2,
        peak_fp16_tflops=165.2,
        peak_fp32_tflops=82.6,
        l2_cache_mb=72.0,
        tdp_w=450,
        capabilities=GPUCapabilities(
            fp8=False, tma=False, async_copy=True,
        ),
    ),
    SKUSpec(
        name="NVIDIA RTX 6000 Ada Generation",
        family=ArchFamily.ADA_LOVELACE,
        compute_capability=(8, 9),
        memory_type="GDDR6",
        memory_bw_gbps=960.0,
        peak_bf16_tflops=363.0,
        peak_fp16_tflops=363.0,
        peak_fp32_tflops=91.1,
        l2_cache_mb=96.0,
        tdp_w=300,
        capabilities=GPUCapabilities(
            fp8=False, tma=False, async_copy=True,
        ),
    ),
    SKUSpec(
        name="NVIDIA L40S",
        family=ArchFamily.ADA_LOVELACE,
        compute_capability=(8, 9),
        memory_type="GDDR6",
        memory_bw_gbps=864.0,
        peak_bf16_tflops=362.0,
        peak_fp16_tflops=362.0,
        peak_fp32_tflops=90.5,
        l2_cache_mb=48.0,
        tdp_w=350,
        capabilities=GPUCapabilities(
            fp8=False, tma=False, async_copy=True,
        ),
    ),
    SKUSpec(
        name="NVIDIA L4",
        family=ArchFamily.ADA_LOVELACE,
        compute_capability=(8, 9),
        memory_type="GDDR6",
        memory_bw_gbps=300.0,
        peak_bf16_tflops=121.0,
        peak_fp16_tflops=121.0,
        peak_fp32_tflops=30.3,
        l2_cache_mb=24.0,
        tdp_w=72,
        capabilities=GPUCapabilities(
            fp8=False, tma=False, async_copy=True,
        ),
    ),
    # ---- Ampere ------------------------------------------------------------
    SKUSpec(
        name="NVIDIA A100-SXM4-80GB",
        family=ArchFamily.AMPERE,
        compute_capability=(8, 0),
        memory_type="HBM2e",
        memory_bw_gbps=2039.0,
        peak_bf16_tflops=312.0,
        peak_fp16_tflops=312.0,
        peak_fp32_tflops=19.5,
        l2_cache_mb=40.0,
        tdp_w=400,
        capabilities=GPUCapabilities(
            fp8=False, tma=False, async_copy=True,
            multi_instance_gpu=True,
        ),
    ),
    SKUSpec(
        name="NVIDIA A100-SXM4-40GB",
        family=ArchFamily.AMPERE,
        compute_capability=(8, 0),
        memory_type="HBM2",
        memory_bw_gbps=1555.0,
        peak_bf16_tflops=312.0,
        peak_fp16_tflops=312.0,
        peak_fp32_tflops=19.5,
        l2_cache_mb=40.0,
        tdp_w=400,
        capabilities=GPUCapabilities(
            fp8=False, tma=False, async_copy=True,
            multi_instance_gpu=True,
        ),
    ),
    SKUSpec(
        name="NVIDIA GeForce RTX 3090",
        family=ArchFamily.AMPERE,
        compute_capability=(8, 6),
        memory_type="GDDR6X",
        memory_bw_gbps=936.0,
        peak_bf16_tflops=142.0,
        peak_fp16_tflops=142.0,
        peak_fp32_tflops=35.6,
        l2_cache_mb=6.0,
        tdp_w=350,
        capabilities=GPUCapabilities(
            fp8=False, tma=False, async_copy=True,
        ),
    ),
    SKUSpec(
        name="NVIDIA RTX A5000",
        family=ArchFamily.AMPERE,
        compute_capability=(8, 6),
        memory_type="GDDR6",
        memory_bw_gbps=768.0,
        peak_bf16_tflops=222.2,
        peak_fp16_tflops=222.2,
        peak_fp32_tflops=55.5,
        l2_cache_mb=6.0,
        tdp_w=230,
        capabilities=GPUCapabilities(
            fp8=False, tma=False, async_copy=True,
        ),
    ),
    # ---- Blackwell consumer (projected, based on public specs) -------------
    SKUSpec(
        name="NVIDIA GeForce RTX 5090",
        family=ArchFamily.GRACE_BLACKWELL,
        compute_capability=(12, 0),   # or 12.1 depending on exact SKU
        memory_type="GDDR7",
        memory_bw_gbps=1792.0,
        peak_bf16_tflops=290.0,
        peak_fp16_tflops=290.0,
        peak_fp32_tflops=145.0,
        peak_fp8_tflops=580.0,
        peak_fp4_tflops=1160.0,
        l2_cache_mb=96.0,
        tdp_w=575,
        capabilities=GPUCapabilities(
            fp8=True, fp4=True, tma=True, wgmma=True, async_copy=True,
            persistent_cache=True,
        ),
    ),
]

# Map exact nvidia-smi names → SKU index for fast lookup
_NAME_TO_SKU: dict[str, SKUSpec] = {s.name: s for s in _SKU_TABLE}

# Fuzzy-match regexes for names that vary by driver / vendor
_FUZZY_PATTERNS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"H100.*80GB.*HBM3", re.I), "NVIDIA H100 80GB HBM3"),
    (re.compile(r"H100.*PCIe", re.I), "NVIDIA H100 PCIe"),
    (re.compile(r"H200", re.I), "NVIDIA H200"),
    (re.compile(r"B200", re.I), "NVIDIA B200"),
    (re.compile(r"GB200", re.I), "NVIDIA GB200"),
    (re.compile(r"RTX 4090", re.I), "NVIDIA GeForce RTX 4090"),
    (re.compile(r"RTX 5090", re.I), "NVIDIA GeForce RTX 5090"),
    (re.compile(r"RTX 6000 Ada", re.I), "NVIDIA RTX 6000 Ada Generation"),
    (re.compile(r"L40S", re.I), "NVIDIA L40S"),
    (re.compile(r"L4", re.I), "NVIDIA L4"),
    (re.compile(r"A100.*80GB", re.I), "NVIDIA A100-SXM4-80GB"),
    (re.compile(r"A100.*40GB", re.I), "NVIDIA A100-SXM4-40GB"),
    (re.compile(r"A100", re.I), "NVIDIA A100-SXM4-80GB"),
    (re.compile(r"RTX 3090", re.I), "NVIDIA GeForce RTX 3090"),
    (re.compile(r"RTX A5000", re.I), "NVIDIA RTX A5000"),
]


def _lookup_sku(name: str) -> Optional[SKUSpec]:
    """Try exact match, then fuzzy regex match."""
    if name in _NAME_TO_SKU:
        return _NAME_TO_SKU[name]
    for pat, canonical in _FUZZY_PATTERNS:
        if pat.search(name):
            return _NAME_TO_SKU.get(canonical)
    return None


# =====================================================================================
# Runtime detected GPU info
# =====================================================================================

@dataclass
class DetectedGPU:
    """All known information about the GPU we are running on."""
    device_id: int
    name: str                       # Raw nvidia-smi name
    sku: Optional[SKUSpec]          # Known SKU entry (None if unknown)
    family: ArchFamily
    compute_capability: tuple[int, int]
    total_memory_gb: float
    pci_bus_id: str

    # Populated from SKU or inferred
    memory_type: str = "unknown"
    peak_bf16_tflops: Optional[float] = None
    peak_fp16_tflops: Optional[float] = None
    peak_fp32_tflops: Optional[float] = None
    peak_fp8_tflops: Optional[float] = None
    peak_fp4_tflops: Optional[float] = None
    memory_bw_gbps: Optional[float] = None
    l2_cache_mb: Optional[float] = None
    tdp_w: Optional[int] = None
    capabilities: GPUCapabilities = field(default_factory=GPUCapabilities)

    # Runtime measurements (populated by peak.py)
    measured_bw_gbps: Optional[float] = None
    measured_compute_bf16_tflops: Optional[float] = None
    measured_l2_bw_gbps: Optional[float] = None

    @property
    def sm_version(self) -> str:
        major, minor = self.compute_capability
        return f"sm_{major}{minor}"

    @property
    def is_datacenter(self) -> bool:
        # Datacenter GPUs are characterized by HBM memory and enterprise features.
        # Some workstation cards (e.g. RTX A5000, RTX 6000 Ada) are Ampere/Ada but
        # use GDDR and lack FP8/TMA — they behave more like consumer cards.
        if self.memory_type.startswith("HBM"):
            return True
        if self.sku is not None:
            return self.sku.name in ("NVIDIA A100-SXM4-80GB", "NVIDIA A100-SXM4-40GB")
        return False

    @property
    def is_consumer(self) -> bool:
        # Anything with GDDR* memory or Grace-Blackwell consumer SKUs
        if self.memory_type.startswith("GDDR") or self.memory_type == "LPDDR5X":
            return True
        return self.family in (ArchFamily.ADA_LOVELACE, ArchFamily.GRACE_BLACKWELL)

    @property
    def supports_fp8(self) -> bool:
        return self.capabilities.fp8

    @property
    def supports_fp4(self) -> bool:
        return self.capabilities.fp4

    @property
    def is_hopper(self) -> bool:
        return self.family == ArchFamily.HOPPER

    @property
    def is_blackwell(self) -> bool:
        return self.family in (ArchFamily.BLACKWELL, ArchFamily.BLACKWELL_ULTRA,
                               ArchFamily.GRACE_BLACKWELL)

    def summary(self) -> str:
        lines = [
            f"GPU {self.device_id}: {self.name}",
            f"  Architecture: {self.family.value}  ({self.sm_version})",
            f"  Memory: {self.total_memory_gb:.1f} GB  ({self.memory_type})",
        ]
        if self.peak_bf16_tflops:
            lines.append(f"  Peak bf16: {self.peak_bf16_tflops:.1f} TFLOPS  (theoretical)")
        if self.measured_compute_bf16_tflops:
            lines.append(f"  Peak bf16: {self.measured_compute_bf16_tflops:.1f} TFLOPS  (measured)")
        if self.memory_bw_gbps:
            lines.append(f"  Peak HBM:  {self.memory_bw_gbps:.0f} GB/s  (theoretical)")
        if self.measured_bw_gbps:
            lines.append(f"  Peak HBM:  {self.measured_bw_gbps:.0f} GB/s  (measured)")
        caps = []
        if self.capabilities.fp8:
            caps.append("FP8")
        if self.capabilities.fp4:
            caps.append("FP4")
        if self.capabilities.tma:
            caps.append("TMA")
        if caps:
            lines.append(f"  Capabilities: {', '.join(caps)}")
        return "\n".join(lines)


# =====================================================================================
# Detection
# =====================================================================================

def _detect_family_from_cc(major: int, minor: int) -> ArchFamily:
    """Map compute capability to architecture family."""
    if major == 8:
        if minor == 0:
            return ArchFamily.AMPERE
        if minor == 6 or minor == 7:
            return ArchFamily.AMPERE  # GA102/GA104 consumer Ampere
        if minor == 9:
            return ArchFamily.ADA_LOVELACE
        return ArchFamily.AMPERE
    if major == 9:
        return ArchFamily.HOPPER
    if major == 10:
        if minor >= 3:
            return ArchFamily.BLACKWELL_ULTRA
        return ArchFamily.BLACKWELL
    if major == 12:
        return ArchFamily.GRACE_BLACKWELL
    return ArchFamily.UNKNOWN


def detect_gpu(device_id: int = 0) -> DetectedGPU:
    """Detect the GPU at ``device_id`` and return a populated ``DetectedGPU``."""
    if not torch.cuda.is_available():
        return DetectedGPU(
            device_id=-1,
            name="cpu",
            sku=None,
            family=ArchFamily.UNKNOWN,
            compute_capability=(0, 0),
            total_memory_gb=0.0,
            pci_bus_id="",
            memory_type="system_ram",
        )

    props = torch.cuda.get_device_properties(device_id)
    raw_name = torch.cuda.get_device_name(device_id)
    total_mem_gb = props.total_memory / (1024 ** 3)
    cc = (props.major, props.minor)
    family = _detect_family_from_cc(*cc)
    sku = _lookup_sku(raw_name)

    gpu = DetectedGPU(
        device_id=device_id,
        name=raw_name,
        sku=sku,
        family=family,
        compute_capability=cc,
        total_memory_gb=total_mem_gb,
        pci_bus_id=getattr(props, "pci_bus_id", ""),
    )

    # Enrich from SKU if known
    if sku is not None:
        gpu.memory_type = sku.memory_type
        gpu.peak_bf16_tflops = sku.peak_bf16_tflops
        gpu.peak_fp16_tflops = sku.peak_fp16_tflops
        gpu.peak_fp32_tflops = sku.peak_fp32_tflops
        gpu.peak_fp8_tflops = sku.peak_fp8_tflops
        gpu.peak_fp4_tflops = sku.peak_fp4_tflops
        gpu.memory_bw_gbps = sku.memory_bw_gbps
        gpu.l2_cache_mb = sku.l2_cache_mb
        gpu.tdp_w = sku.tdp_w
        gpu.capabilities = sku.capabilities
    else:
        # Unknown GPU — infer what we can from compute capability
        gpu.memory_type = _infer_memory_type(family, raw_name)
        gpu.capabilities = _infer_capabilities(family)
        # Leave peaks as None so dynamic measurement becomes the only source

    return gpu


def _infer_memory_type(family: ArchFamily, raw_name: str) -> str:
    if family in (ArchFamily.HOPPER, ArchFamily.BLACKWELL, ArchFamily.BLACKWELL_ULTRA):
        return "HBM3e" if "H200" in raw_name or "B200" in raw_name or "GB200" in raw_name else "HBM3"
    if family == ArchFamily.AMPERE:
        return "HBM2e" if "A100" in raw_name else "GDDR6X"
    if family == ArchFamily.ADA_LOVELACE:
        return "GDDR6X" if "4090" in raw_name else "GDDR6"
    if family == ArchFamily.GRACE_BLACKWELL:
        return "GDDR7"
    return "unknown"


def _infer_capabilities(family: ArchFamily) -> GPUCapabilities:
    """Infer capabilities from architecture family alone."""
    base = GPUCapabilities()
    if family == ArchFamily.AMPERE:
        return GPUCapabilities(async_copy=True)
    if family == ArchFamily.ADA_LOVELACE:
        return GPUCapabilities(async_copy=True, cudagraph_trees=True)
    if family == ArchFamily.HOPPER:
        return GPUCapabilities(
            fp8=True, tma=True, wgmma=True, async_copy=True,
            persistent_cache=True, nvlink4=True, multi_instance_gpu=True,
        )
    if family in (ArchFamily.BLACKWELL, ArchFamily.BLACKWELL_ULTRA):
        return GPUCapabilities(
            fp8=True, fp4=True, tma=True, wgmma=True, async_copy=True,
            persistent_cache=True, nvlink5=True, multi_instance_gpu=True,
        )
    if family == ArchFamily.GRACE_BLACKWELL:
        return GPUCapabilities(
            fp8=True, fp4=True, tma=True, wgmma=True, async_copy=True,
            persistent_cache=True,
        )
    return base


# =====================================================================================
# Architecture-specific PyTorch / Triton / CUDA configuration
# =====================================================================================

def configure_pytorch(gpu: DetectedGPU, *, verbose: bool = False,
                        enable_cudagraphs: bool = True) -> None:
    """Apply architecture-specific PyTorch, Inductor, and Triton settings.

    This should be called once per process, ideally right after ``torch`` is
    imported and before any model construction or compilation.

    Parameters
    ----------
    enable_cudagraphs:
        If False, skips enabling ``triton.cudagraph_trees`` even if the GPU
        supports it.  Use this when benchmarking models that reuse tensors
        across forward calls and are not cudagraph-safe.
    """
    import torch._inductor.config as inductor_cfg

    # ---- Universal settings ------------------------------------------------
    inductor_cfg.triton.unique_kernel_names = True
    inductor_cfg.aggressive_fusion = True

    # CUDA graph trees are safe on all modern GPUs (Pascal+) but especially
    # beneficial on datacenter cards where kernel-launch overhead matters.
    if enable_cudagraphs and gpu.capabilities.cudagraph_trees:
        inductor_cfg.triton.cudagraph_trees = True
        inductor_cfg.triton.cudagraphs = True

    # ---- Family-specific settings ------------------------------------------
    if gpu.family == ArchFamily.HOPPER:
        _configure_hopper(gpu, verbose=verbose)
    elif gpu.family in (ArchFamily.BLACKWELL, ArchFamily.BLACKWELL_ULTRA):
        _configure_blackwell(gpu, verbose=verbose)
    elif gpu.family == ArchFamily.GRACE_BLACKWELL:
        _configure_grace_blackwell(gpu, verbose=verbose)
    elif gpu.family == ArchFamily.ADA_LOVELACE:
        _configure_ada(gpu, verbose=verbose)
    elif gpu.family == ArchFamily.AMPERE:
        _configure_ampere(gpu, verbose=verbose)

    # ---- Environment variables ---------------------------------------------
    _set_env_for_gpu(gpu)

    if verbose:
        print(f"[hw_config] Configured PyTorch for {gpu.name} ({gpu.family.value})")


def _set_env_for_gpu(gpu: DetectedGPU) -> None:
    """Set process-level environment variables that affect JIT compilation."""
    arch_list = _torch_cuda_arch_list(gpu)
    if arch_list:
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", arch_list)
        os.environ.setdefault("CMAKE_CUDA_ARCHITECTURES", arch_list.replace(".", ""))

    # Memory allocator tuning — different strategies for HBM vs GDDR
    if gpu.is_datacenter and gpu.memory_type.startswith("HBM"):
        # HBM has enough bandwidth that expanding the alloc pool aggressively
        # reduces fragmentation without hurting throughput.
        os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    elif gpu.is_consumer:
        # Consumer GPUs have less VRAM; be more conservative.
        os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True,max_split_size_mb:512")


def _torch_cuda_arch_list(gpu: DetectedGPU) -> str:
    """Return TORCH_CUDA_ARCH_LIST value for the detected GPU."""
    cc = gpu.compute_capability
    if cc == (0, 0):
        return ""
    # Blackwell consumer SM 12.x needs explicit handling; some PyTorch builds
    # don't know about it yet.
    major, minor = cc
    return f"{major}.{minor}"


def _configure_hopper(gpu: DetectedGPU, *, verbose: bool = False) -> None:
    import torch._inductor.config as inductor_cfg
    # Hopper benefits strongly from CUTLASS + TRITON autotune because
    # wgmma and TMA require specific kernel shapes.
    inductor_cfg.max_autotune_gemm_backends = "CUTLASS,TRITON,ATEN"
    inductor_cfg.cuda.cutlass_enabled_ops = "all"
    # FP8 is native on Hopper; enable if available in this PyTorch build
    if gpu.capabilities.fp8 and hasattr(inductor_cfg, "cuda" ):
        try:
            inductor_cfg.cuda.enable_fp8 = True
        except Exception:
            pass
    # Persistent kernels (TMA-based) are generally winning on Hopper
    inductor_cfg.max_autotune = True


def _configure_blackwell(gpu: DetectedGPU, *, verbose: bool = False) -> None:
    import torch._inductor.config as inductor_cfg
    # Blackwell has 5th-gen Tensor Cores and TMA v2; CUTLASS 3.8+ and Triton 3.2+
    # are required for good perf. We autotune aggressively.
    inductor_cfg.max_autotune_gemm_backends = "CUTLASS,TRITON,ATEN"
    inductor_cfg.cuda.cutlass_enabled_ops = "all"
    inductor_cfg.max_autotune = True
    # FP4/FP8 are native; enable if the build supports it
    if gpu.capabilities.fp8:
        try:
            inductor_cfg.cuda.enable_fp8 = True
        except Exception:
            pass
    # Blackwell benefits from larger epilogue fusion because TMA can stream
    # results directly to HBM without register spilling.
    inductor_cfg.epilogue_fusion = True
    inductor_cfg.padding = True


def _configure_grace_blackwell(gpu: DetectedGPU, *, verbose: bool = False) -> None:
    # GB10/GB20 is similar to Blackwell but with unified memory via NVLink-C2C.
    # The main difference is that page-migration heuristics matter more.
    _configure_blackwell(gpu, verbose=verbose)
    # Unified memory hints
    os.environ.setdefault("CUDA_MANAGED_FORCE_DEVICE_ALLOC", "1")


def _configure_ada(gpu: DetectedGPU, *, verbose: bool = False) -> None:
    import torch._inductor.config as inductor_cfg
    # Ada has fast GDDR6X but smaller L2 than Hopper; avoid excessive tiling.
    inductor_cfg.max_autotune_gemm_backends = "TRITON,ATEN"
    inductor_cfg.max_autotune = True


def _configure_ampere(gpu: DetectedGPU, *, verbose: bool = False) -> None:
    import torch._inductor.config as inductor_cfg
    # Ampere is mature; Triton is usually sufficient.
    inductor_cfg.max_autotune_gemm_backends = "TRITON,ATEN"
    inductor_cfg.max_autotune = True


# =====================================================================================
# Architecture-aware benchmark tuning
# =====================================================================================

@dataclass
class BenchTuning:
    """Optimal micro-benchmark parameters for a given GPU."""
    # Bandwidth measurement
    bw_tensor_mib: int = 256        # Size of HBM bandwidth test tensor (MiB)
    bw_duration_s: float = 1.0
    # Compute measurement
    gemm_m_min: int = 2048          # Minimum square GEMM dimension
    gemm_m_max: int = 8192          # Maximum square GEMM dimension
    gemm_duration_s: float = 1.5
    # L2 measurement
    l2_tensor_mib: int = 4
    l2_duration_s: float = 0.8
    # Recommended dtypes for benchmarking
    preferred_compute_dtype: str = "bfloat16"
    fallback_compute_dtype: str = "float16"


def get_bench_tuning(gpu: DetectedGPU) -> BenchTuning:
    """Return architecture-tuned benchmark parameters.

    The key insight is that different memory technologies need different
    tensor sizes to saturate:
      • HBM3/HBM3e  → very wide bus, needs 256-512 MiB+ to hit steady state
      • GDDR6X/GDDR7 → narrower but very fast; 128-256 MiB usually enough
      • HBM2e       → 128-256 MiB
    """
    t = BenchTuning()

    if gpu.family == ArchFamily.HOPPER:
        t.bw_tensor_mib = 512
        t.gemm_m_min = 4096
        t.gemm_m_max = 16384
        t.gemm_duration_s = 2.0
        t.preferred_compute_dtype = "bfloat16"
    elif gpu.family in (ArchFamily.BLACKWELL, ArchFamily.BLACKWELL_ULTRA):
        t.bw_tensor_mib = 512
        t.gemm_m_min = 4096
        t.gemm_m_max = 16384
        t.gemm_duration_s = 2.0
        # Blackwell has native FP4/FP8; if the model supports it, fp8 is best
        t.preferred_compute_dtype = "float8_e4m3fn" if gpu.capabilities.fp8 else "bfloat16"
    elif gpu.family == ArchFamily.GRACE_BLACKWELL:
        t.bw_tensor_mib = 256
        t.gemm_m_min = 4096
        t.gemm_m_max = 12288
        t.preferred_compute_dtype = "float8_e4m3fn" if gpu.capabilities.fp8 else "bfloat16"
    elif gpu.family == ArchFamily.ADA_LOVELACE:
        t.bw_tensor_mib = 256
        t.gemm_m_min = 2048
        t.gemm_m_max = 8192
        t.preferred_compute_dtype = "bfloat16"
    elif gpu.family == ArchFamily.AMPERE:
        if gpu.memory_type.startswith("HBM"):
            t.bw_tensor_mib = 256
            t.gemm_m_min = 2048
            t.gemm_m_max = 8192
        else:
            t.bw_tensor_mib = 128
            t.gemm_m_min = 2048
            t.gemm_m_max = 8192
        # A100 supports bf16; GA102 (RTX 3090) does not natively (emulated)
        if "A100" in gpu.name:
            t.preferred_compute_dtype = "bfloat16"
        else:
            t.preferred_compute_dtype = "float16"
            t.fallback_compute_dtype = "float32"

    return t


# =====================================================================================
# Convenience: detect primary GPU and auto-configure
# =====================================================================================

_PRIMARY_GPU: Optional[DetectedGPU] = None


def get_primary_gpu() -> DetectedGPU:
    """Return cached ``DetectedGPU`` for cuda:0 (or CPU stub)."""
    global _PRIMARY_GPU
    if _PRIMARY_GPU is None:
        _PRIMARY_GPU = detect_gpu(device_id=0)
    return _PRIMARY_GPU


def auto_configure_pytorch(*, verbose: bool = False) -> DetectedGPU:
    """Detect GPU and apply all architecture-specific configurations.

    Returns the ``DetectedGPU`` so callers can log it or make further decisions.
    """
    gpu = get_primary_gpu()
    if gpu.device_id >= 0:
        configure_pytorch(gpu, verbose=verbose)
    return gpu


# =====================================================================================
# Integration helpers for perf.py / bench system
# =====================================================================================

def gpu_peak_from_specs() -> tuple[Optional[float], Optional[float], str]:
    """Return (peak_bf16_tflops, peak_bw_gbps, gpu_name) from SKU table.

    This is a drop-in augmentation for ``perf.gpu_peak()``.  If the GPU is not
    known, returns (None, None, name) so the caller can fall back to dynamic
    measurement.
    """
    gpu = get_primary_gpu()
    return (
        gpu.peak_bf16_tflops,
        gpu.memory_bw_gbps,
        gpu.name,
    )


def recommend_dtype_for_benchmark(gpu: Optional[DetectedGPU] = None) -> str:
    """Recommend the best compute dtype for benchmarking on this GPU."""
    if gpu is None:
        gpu = get_primary_gpu()
    if gpu.device_id < 0:
        return "float32"
    tuning = get_bench_tuning(gpu)
    return tuning.preferred_compute_dtype


def recommend_batch_size_range(gpu: Optional[DetectedGPU] = None) -> list[int]:
    """Recommend a sensible batch-size sweep for this GPU's memory capacity."""
    if gpu is None:
        gpu = get_primary_gpu()
    mem = gpu.total_memory_gb
    if mem >= 80:
        return [1, 4, 16, 32, 64]
    if mem >= 40:
        return [1, 4, 16, 32]
    if mem >= 24:
        return [1, 4, 8, 16]
    if mem >= 16:
        return [1, 2, 4, 8]
    return [1, 2, 4]
