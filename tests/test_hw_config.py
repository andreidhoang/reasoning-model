"""
Tests for reasoning_model.bench.hw_config

These tests verify GPU architecture detection, SKU lookup, and configuration
logic without requiring the actual hardware (where possible).
"""

from __future__ import annotations

import pytest

from reasoning_model.bench.hw_config import (
    ArchFamily,
    SKUSpec,
    GPUCapabilities,
    _detect_family_from_cc,
    _lookup_sku,
    _infer_memory_type,
    _infer_capabilities,
    get_bench_tuning,
)


class TestArchFamilyDetection:
    def test_ampere_a100(self):
        assert _detect_family_from_cc(8, 0) == ArchFamily.AMPERE

    def test_ampere_ga102(self):
        assert _detect_family_from_cc(8, 6) == ArchFamily.AMPERE

    def test_ada_lovelace(self):
        assert _detect_family_from_cc(8, 9) == ArchFamily.ADA_LOVELACE

    def test_hopper(self):
        assert _detect_family_from_cc(9, 0) == ArchFamily.HOPPER

    def test_blackwell(self):
        assert _detect_family_from_cc(10, 0) == ArchFamily.BLACKWELL

    def test_blackwell_ultra(self):
        assert _detect_family_from_cc(10, 3) == ArchFamily.BLACKWELL_ULTRA

    def test_grace_blackwell(self):
        assert _detect_family_from_cc(12, 1) == ArchFamily.GRACE_BLACKWELL

    def test_unknown_future(self):
        assert _detect_family_from_cc(15, 0) == ArchFamily.UNKNOWN


class TestSKULookup:
    def test_exact_match_h100(self):
        sku = _lookup_sku("NVIDIA H100 80GB HBM3")
        assert sku is not None
        assert sku.family == ArchFamily.HOPPER
        assert sku.memory_bw_gbps == 3350.0

    def test_exact_match_rtx4090(self):
        sku = _lookup_sku("NVIDIA GeForce RTX 4090")
        assert sku is not None
        assert sku.family == ArchFamily.ADA_LOVELACE

    def test_fuzzy_h200(self):
        sku = _lookup_sku("NVIDIA H200 141GB")
        assert sku is not None
        assert sku.name == "NVIDIA H200"
        assert sku.memory_bw_gbps == 4800.0

    def test_fuzzy_b200(self):
        sku = _lookup_sku("NVIDIA B200")
        assert sku is not None
        assert sku.family == ArchFamily.BLACKWELL
        assert sku.peak_fp4_tflops == 9000.0

    def test_fuzzy_rtx5090(self):
        sku = _lookup_sku("NVIDIA GeForce RTX 5090")
        assert sku is not None
        assert sku.family == ArchFamily.GRACE_BLACKWELL

    def test_unknown_gpu(self):
        sku = _lookup_sku("NVIDIA Tesla K80")
        assert sku is None


class TestCapabilityInference:
    def test_hopper_capabilities(self):
        caps = _infer_capabilities(ArchFamily.HOPPER)
        assert caps.fp8 is True
        assert caps.tma is True
        assert caps.wgmma is True
        assert caps.fp4 is False

    def test_blackwell_capabilities(self):
        caps = _infer_capabilities(ArchFamily.BLACKWELL)
        assert caps.fp8 is True
        assert caps.fp4 is True
        assert caps.tma is True
        assert caps.nvlink5 is True

    def test_ada_capabilities(self):
        caps = _infer_capabilities(ArchFamily.ADA_LOVELACE)
        assert caps.fp8 is False
        assert caps.tma is False
        assert caps.async_copy is True

    def test_ampere_capabilities(self):
        caps = _infer_capabilities(ArchFamily.AMPERE)
        assert caps.fp8 is False
        assert caps.tma is False


class TestMemoryTypeInference:
    def test_hopper_hbm3(self):
        assert _infer_memory_type(ArchFamily.HOPPER, "NVIDIA H100") == "HBM3"

    def test_hopper_hbm3e(self):
        assert _infer_memory_type(ArchFamily.HOPPER, "NVIDIA H200") == "HBM3e"

    def test_blackwell_hbm3e(self):
        assert _infer_memory_type(ArchFamily.BLACKWELL, "NVIDIA B200") == "HBM3e"

    def test_ada_gddr6x(self):
        assert _infer_memory_type(ArchFamily.ADA_LOVELACE, "NVIDIA GeForce RTX 4090") == "GDDR6X"

    def test_ada_gddr6(self):
        assert _infer_memory_type(ArchFamily.ADA_LOVELACE, "NVIDIA L40S") == "GDDR6"


class TestBenchTuning:
    def test_hopper_tuning(self):
        from reasoning_model.bench.hw_config import DetectedGPU
        gpu = DetectedGPU(
            device_id=0,
            name="NVIDIA H100 80GB HBM3",
            sku=_lookup_sku("NVIDIA H100 80GB HBM3"),
            family=ArchFamily.HOPPER,
            compute_capability=(9, 0),
            total_memory_gb=80.0,
            pci_bus_id="",
        )
        gpu.memory_type = "HBM3"
        gpu.capabilities = _infer_capabilities(ArchFamily.HOPPER)
        t = get_bench_tuning(gpu)
        assert t.bw_tensor_mib == 512
        assert t.gemm_m_min == 4096
        assert t.gemm_m_max == 16384
        assert t.preferred_compute_dtype == "bfloat16"

    def test_blackwell_tuning(self):
        from reasoning_model.bench.hw_config import DetectedGPU
        gpu = DetectedGPU(
            device_id=0,
            name="NVIDIA B200",
            sku=_lookup_sku("NVIDIA B200"),
            family=ArchFamily.BLACKWELL,
            compute_capability=(10, 0),
            total_memory_gb=192.0,
            pci_bus_id="",
        )
        gpu.memory_type = "HBM3e"
        gpu.capabilities = _infer_capabilities(ArchFamily.BLACKWELL)
        t = get_bench_tuning(gpu)
        assert t.bw_tensor_mib == 512
        assert t.preferred_compute_dtype == "float8_e4m3fn"

    def test_rtx4090_tuning(self):
        from reasoning_model.bench.hw_config import DetectedGPU
        gpu = DetectedGPU(
            device_id=0,
            name="NVIDIA GeForce RTX 4090",
            sku=_lookup_sku("NVIDIA GeForce RTX 4090"),
            family=ArchFamily.ADA_LOVELACE,
            compute_capability=(8, 9),
            total_memory_gb=24.0,
            pci_bus_id="",
        )
        gpu.memory_type = "GDDR6X"
        gpu.capabilities = _infer_capabilities(ArchFamily.ADA_LOVELACE)
        t = get_bench_tuning(gpu)
        assert t.bw_tensor_mib == 256
        assert t.gemm_m_max == 8192
        assert t.preferred_compute_dtype == "bfloat16"

    def test_rtx3090_tuning(self):
        from reasoning_model.bench.hw_config import DetectedGPU
        gpu = DetectedGPU(
            device_id=0,
            name="NVIDIA GeForce RTX 3090",
            sku=_lookup_sku("NVIDIA GeForce RTX 3090"),
            family=ArchFamily.AMPERE,
            compute_capability=(8, 6),
            total_memory_gb=24.0,
            pci_bus_id="",
        )
        gpu.memory_type = "GDDR6X"
        gpu.capabilities = _infer_capabilities(ArchFamily.AMPERE)
        t = get_bench_tuning(gpu)
        assert t.bw_tensor_mib == 128
        assert t.preferred_compute_dtype == "float16"


class TestSKUTableCompleteness:
    def test_all_skus_have_required_fields(self):
        from reasoning_model.bench.hw_config import _SKU_TABLE
        for sku in _SKU_TABLE:
            assert sku.name
            assert sku.family != ArchFamily.UNKNOWN
            assert sku.memory_type
            assert sku.memory_bw_gbps > 0
            assert sku.peak_bf16_tflops > 0
            assert sku.peak_fp16_tflops > 0
            assert sku.peak_fp32_tflops > 0

    def test_hopper_fp8_peaks(self):
        from reasoning_model.bench.hw_config import _SKU_TABLE
        hopper_skus = [s for s in _SKU_TABLE if s.family == ArchFamily.HOPPER]
        for sku in hopper_skus:
            assert sku.peak_fp8_tflops is not None
            assert sku.peak_fp8_tflops > sku.peak_bf16_tflops

    def test_blackwell_fp4_peaks(self):
        from reasoning_model.bench.hw_config import _SKU_TABLE
        bw_skus = [s for s in _SKU_TABLE if s.family in (
            ArchFamily.BLACKWELL, ArchFamily.BLACKWELL_ULTRA, ArchFamily.GRACE_BLACKWELL
        )]
        for sku in bw_skus:
            assert sku.peak_fp4_tflops is not None
            assert sku.peak_fp4_tflops > sku.peak_fp8_tflops > sku.peak_bf16_tflops
