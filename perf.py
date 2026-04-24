"""
Inference performance profiler — production-grade benchmarking for autoregressive LMs.

What this measures (and why frontier inference engineers care):

    Latency
    -------
    TTFT  (time to first token)         user-facing chat lag
    TPOT  (time per output token)       streaming smoothness; 1/TPOT = decode tok/s
    E2E   (prompt → last token)         total request latency
    p50/p95/p99 over trials             distribution, not just mean

    Throughput
    ----------
    prefill_throughput  (input tok/s)   how fast you chew through context
    decode_throughput   (output tok/s)  per-request decode rate
    aggregate_tps       (B × per-req)   system-wide token output

    Hardware utilization (the most diagnostic numbers)
    ---------------------
    MFU  = achieved_FLOPS / peak_FLOPS  prefill is matmul-bound; tells you whether
                                        more speed needs hardware or better kernels
    MBU  = achieved_BW / peak_HBM_BW    decode is bandwidth-bound (weights re-read
                                        every step); diagnoses fused-kernel gaps
    peak_vram_mb                        capacity planning

    Numerical health
    ----------------
    nan_rate                            sign of overflow / bad init / dtype issue
    mean_entropy of softmax(logits)     model uncertainty
    mean_top1_prob                      argmax confidence

Timing methodology:
    All GPU-side measurements use `torch.cuda.Event(enable_timing=True)` because
    `time.time()` on async CUDA work measures kernel-dispatch latency, not work
    actually done. Events record on the stream and report real GPU time.

References:
    MFU/MBU framing follows the PaLM paper (Chowdhery et al., 2022) and the vLLM
    + Triton/Anyscale benchmarking conventions adopted across frontier labs.
"""

from __future__ import annotations

import json
import math
import statistics
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from typing import Callable, Optional

import torch
import torch.nn.functional as F


# =====================================================================================
# GPU peak specs (bf16 dense TFLOPS, HBM/GDDR bandwidth GB/s)
# =====================================================================================
# Sources: NVIDIA datasheets. "Dense" = without 2:4 sparsity.
# When a GPU isn't in this table, MFU/MBU are reported as None with a warning.

# =====================================================================================
# GPU peak specs (bf16 dense TFLOPS, HBM/GDDR bandwidth GB/s)
# =====================================================================================
# Sources: NVIDIA datasheets. "Dense" = without 2:4 sparsity.
# When a GPU isn't in this table, ``gpu_peak()`` falls back to:
#   1. reasoning_model.bench.hw_config SKU database
#   2. Dynamic measurement via reasoning_model.bench.peak
#
# This table is kept for backward compatibility; new GPUs should be added to
# hw_config.py (_SKU_TABLE) so architecture detection also works.

GPU_SPECS: dict[str, tuple[float, float]] = {
    # Ampere
    "NVIDIA A100-SXM4-80GB":     (312.0,  2039.0),
    "NVIDIA A100-SXM4-40GB":     (312.0,  1555.0),
    "NVIDIA A100-PCIE-80GB":     (312.0,  1935.0),
    "NVIDIA A100-PCIE-40GB":     (312.0,  1555.0),
    "NVIDIA A40":                (149.7,   696.0),
    "NVIDIA RTX A6000":          (154.8,   768.0),
    "NVIDIA RTX A5000":          (222.2,   768.0),
    "NVIDIA RTX A4000":          ( 76.7,   448.0),
    "NVIDIA GeForce RTX 3090":   (142.0,   936.0),
    "NVIDIA GeForce RTX 3090 Ti":(160.0,  1008.0),
    # Ada Lovelace
    "NVIDIA L4":                 (121.0,   300.0),
    "NVIDIA L40":                (181.0,   864.0),
    "NVIDIA L40S":               (362.0,   864.0),
    "NVIDIA RTX 6000 Ada Generation": (363.0, 960.0),
    "NVIDIA GeForce RTX 4090":   (165.2,  1008.0),
    "NVIDIA GeForce RTX 4080":   (98.8,    716.8),
    "NVIDIA GeForce RTX 4070 Ti":(92.9,    504.0),
    # Hopper
    "NVIDIA H100 PCIe":          (756.0,  2039.0),
    "NVIDIA H100 80GB HBM3":     (989.0,  3350.0),
    "NVIDIA H100":               (989.0,  3350.0),
    "NVIDIA H200":               (989.0,  4800.0),
    # Blackwell
    "NVIDIA B200":               (2250.0, 8000.0),
    "NVIDIA B100":               (1680.0, 6400.0),
    "NVIDIA GB200":              (2500.0, 8000.0),
    "NVIDIA GeForce RTX 5090":   (290.0,  1792.0),
    "NVIDIA GeForce RTX 5080":   (180.0,   960.0),
}


def gpu_peak() -> tuple[Optional[float], Optional[float], str]:
    """Return (peak_bf16_TFLOPS, peak_bandwidth_GB_s, gpu_name) or (None, None, name).

    Resolution order (first match wins):
      1. Dynamic measurement via ``bench.peak`` (measures *this* machine).
      2. SKU database in ``bench.hw_config`` (theoretical datasheet peaks).
      3. Hard-coded ``GPU_SPECS`` table (backward compatibility).
    """
    if not torch.cuda.is_available():
        return None, None, "cpu"
    name = torch.cuda.get_device_name(0)

    # 1. Dynamic measurement (most accurate — reflects this exact card)
    try:
        from reasoning_model.bench.peak import peak_for_utilization
        compute, bw, measured_name = peak_for_utilization()
        if compute and bw:
            return compute, bw, measured_name
    except Exception:
        pass

    # 2. hw_config SKU database (architecture-aware theoretical peaks)
    try:
        from reasoning_model.bench.hw_config import get_primary_gpu
        gpu = get_primary_gpu()
        if gpu.peak_bf16_tflops and gpu.memory_bw_gbps:
            return gpu.peak_bf16_tflops, gpu.memory_bw_gbps, gpu.name
    except Exception:
        pass

    # 3. Legacy hard-coded table
    spec = GPU_SPECS.get(name)
    if spec is not None:
        return spec[0], spec[1], name

    return None, None, name


# =====================================================================================
# Benchmark configuration (the "vconfig")
# =====================================================================================

@dataclass
class BenchmarkConfig:
    """Configuration for one benchmark sweep.

    A single run iterates the cartesian product of `prompt_lens × gen_lens × batch_sizes`,
    measuring `n_trials` repetitions per cell after `n_warmup` discarded warmups.
    """

    # Sweep axes (cartesian product)
    prompt_lens: list[int]   = field(default_factory=lambda: [128, 1024])
    gen_lens:    list[int]   = field(default_factory=lambda: [128])
    batch_sizes: list[int]   = field(default_factory=lambda: [1])

    # Statistical rigor
    n_warmup:    int         = 2
    n_trials:    int         = 5

    # Hardware / dtype
    device:      str         = "cuda"
    dtype:       str         = "bfloat16"   # "bfloat16" | "float16" | "float32"

    # Generation
    do_sample:   bool        = False        # greedy = deterministic, easier to measure
    temperature: float       = 1.0

    # Output health (sample N decode steps to compute entropy / NaN rate)
    health_sample_steps: int = 16

    # Reporting
    output_json_path: Optional[str] = None
    print_pretty: bool       = True


# Common presets — quick smoke vs thorough sweep vs production-style serving
PRESETS: dict[str, Callable[[], BenchmarkConfig]] = {
    "quick":      lambda: BenchmarkConfig(prompt_lens=[128],            gen_lens=[64],          batch_sizes=[1],          n_warmup=1, n_trials=3),
    "standard":   lambda: BenchmarkConfig(prompt_lens=[128, 1024],      gen_lens=[64, 256],     batch_sizes=[1, 4],       n_warmup=2, n_trials=5),
    "thorough":   lambda: BenchmarkConfig(prompt_lens=[128, 1024, 4096], gen_lens=[64, 512],    batch_sizes=[1, 4, 16],   n_warmup=2, n_trials=5),
    "long_ctx":   lambda: BenchmarkConfig(prompt_lens=[8192, 32768],    gen_lens=[64],          batch_sizes=[1],          n_warmup=1, n_trials=3),
    "decode_max": lambda: BenchmarkConfig(prompt_lens=[64],             gen_lens=[1024],        batch_sizes=[1, 8, 32],   n_warmup=2, n_trials=5),
}


# =====================================================================================
# Result dataclasses
# =====================================================================================

@dataclass
class TrialResult:
    """One benchmark cell: (prompt_len, gen_len, batch_size) measured n_trials times."""

    prompt_len:  int
    gen_len:     int
    batch_size:  int

    # Latency (milliseconds) — distributions
    prefill_ms_p50: float
    prefill_ms_p95: float
    decode_ms_per_token_p50: float
    decode_ms_per_token_p95: float
    ttft_ms_p50: float
    ttft_ms_p95: float
    e2e_ms_p50: float
    e2e_ms_p95: float

    # Throughput (tok/s)
    prefill_throughput:  float        # batch * prompt_len / prefill_seconds
    decode_throughput:   float        # 1 / TPOT for a single request
    aggregate_tps:       float        # batch * decode_throughput

    # Hardware utilization
    peak_vram_mb:        float
    mfu_prefill:         Optional[float]   # 0..1
    mbu_decode:          Optional[float]   # 0..1

    # Output health (over `health_sample_steps` decode positions)
    nan_rate:            float
    mean_entropy:        float
    mean_top1_prob:      float

    # Diagnostic
    n_trials:            int
    n_warmup:            int

    # Rich statistics (added by harness-driven benchmarking)
    prefill_ms_mean: Optional[float] = None
    prefill_ms_std: Optional[float] = None
    prefill_ms_min: Optional[float] = None
    prefill_ms_max: Optional[float] = None
    prefill_ms_p25: Optional[float] = None
    prefill_ms_p75: Optional[float] = None
    prefill_ms_p99: Optional[float] = None

    decode_ms_per_token_mean: Optional[float] = None
    decode_ms_per_token_std: Optional[float] = None
    decode_ms_per_token_min: Optional[float] = None
    decode_ms_per_token_max: Optional[float] = None
    decode_ms_per_token_p25: Optional[float] = None
    decode_ms_per_token_p75: Optional[float] = None
    decode_ms_per_token_p99: Optional[float] = None

    ttft_ms_mean: Optional[float] = None
    ttft_ms_std: Optional[float] = None
    ttft_ms_min: Optional[float] = None
    ttft_ms_max: Optional[float] = None
    ttft_ms_p25: Optional[float] = None
    ttft_ms_p75: Optional[float] = None
    ttft_ms_p99: Optional[float] = None

    e2e_ms_mean: Optional[float] = None
    e2e_ms_std: Optional[float] = None
    e2e_ms_min: Optional[float] = None
    e2e_ms_max: Optional[float] = None
    e2e_ms_p25: Optional[float] = None
    e2e_ms_p75: Optional[float] = None
    e2e_ms_p99: Optional[float] = None


@dataclass
class BenchmarkReport:
    model_name:    str
    n_params:      int
    dtype:         str
    device:        str
    gpu_name:      str
    gpu_peak_tflops: Optional[float]
    gpu_peak_bandwidth_gb_s: Optional[float]
    config:        dict
    trials:        list[TrialResult]
    power:         Optional[dict] = None  # set by orchestrator when sampler is provided
    # Architecture enrichment (added by hw_config integration)
    gpu_arch:      Optional[str] = None
    gpu_sm_version: Optional[str] = None
    gpu_memory_type: Optional[str] = None


# =====================================================================================
# FLOPs and bytes math
# =====================================================================================

def estimate_forward_flops(n_params: int, n_tokens: int, n_layers: int = 0,
                           num_heads: int = 0, head_dim: int = 0,
                           seq_len_for_attn: int = 0) -> float:
    """Forward-pass FLOPs estimate.

    Standard transformer approximation: 2 × N × P (Kaplan et al.) where
    N = number of tokens processed, P = non-embedding params. Adds attention's
    quadratic term (4 × L × H × d × T²) when seq_len & layer info provided.
    """
    matmul_flops = 2.0 * n_params * n_tokens
    attn_flops = 0.0
    if n_layers > 0 and num_heads > 0 and head_dim > 0 and seq_len_for_attn > 0:
        # Attention scores QK^T (2 BHTD per head, summed over T) + softmax×V (same)
        attn_flops = 4.0 * n_layers * num_heads * head_dim * (seq_len_for_attn ** 2)
    return matmul_flops + attn_flops


def estimate_decode_bytes(n_params: int, dtype_bytes: int, n_layers_full_attn: int = 0,
                          num_kv_heads: int = 0, head_dim: int = 0,
                          batch_size: int = 1) -> float:
    """Bytes moved per decode step.

    Dominant term: model weights are re-read every step from HBM (~N_params × dtype_bytes,
    shared across the batch). KV cache append is small in comparison for typical sizes
    but included for accuracy.
    """
    weight_bytes = n_params * dtype_bytes
    kv_append_bytes = 0
    if n_layers_full_attn and num_kv_heads and head_dim:
        # K and V each: append 1 token of size (B, kv_heads, 1, head_dim) per full-attn layer
        kv_append_bytes = 2 * n_layers_full_attn * num_kv_heads * head_dim * dtype_bytes * batch_size
    return weight_bytes + kv_append_bytes


def num_full_attention_layers(model) -> int:
    """Count layers that allocate KV cache (full attention only)."""
    cfg = getattr(model, "config", None)
    if cfg is None:
        return 0
    text_cfg = cfg.get_text_config(decoder=True) if hasattr(cfg, "get_text_config") else cfg
    layer_types = getattr(text_cfg, "layer_types", None)
    if layer_types is None:
        return getattr(text_cfg, "num_hidden_layers", 0)
    return sum(1 for lt in layer_types if lt == "full_attention")


# =====================================================================================
# Timing primitives
# =====================================================================================

@contextmanager
def cuda_timer():
    """Context manager that yields a callable returning elapsed milliseconds.

    Uses CUDA events (recorded on the stream) for accurate GPU-side timing — `time.time()`
    measures kernel-dispatch lag, not actual GPU work.
    """
    if torch.cuda.is_available():
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        elapsed = [None]
        def get():
            return elapsed[0]
        try:
            yield get
        finally:
            end.record()
            torch.cuda.synchronize()
            elapsed[0] = start.elapsed_time(end)
    else:
        t0 = time.perf_counter()
        elapsed = [None]
        def get():
            return elapsed[0]
        try:
            yield get
        finally:
            elapsed[0] = (time.perf_counter() - t0) * 1000.0


def percentile(values: list[float], p: float) -> float:
    if not values:
        return float("nan")
    if len(values) == 1:
        return values[0]
    sorted_v = sorted(values)
    k = (len(sorted_v) - 1) * (p / 100.0)
    lo, hi = int(math.floor(k)), int(math.ceil(k))
    if lo == hi:
        return sorted_v[lo]
    return sorted_v[lo] * (hi - k) + sorted_v[hi] * (k - lo)


# =====================================================================================
# Output health
# =====================================================================================

def output_health(logits_samples: list[torch.Tensor]) -> tuple[float, float, float]:
    """Compute (nan_rate, mean_entropy, mean_top1_prob) over collected logit slices.

    Each tensor in `logits_samples` is shape (B, V) — one decode step's last-position logits.
    """
    if not logits_samples:
        return 0.0, float("nan"), float("nan")

    nan_total, n_total = 0, 0
    entropies, top1s = [], []
    for L in logits_samples:
        L_f = L.float()
        n_total += L_f.numel()
        nan_total += int(torch.isnan(L_f).sum().item() + torch.isinf(L_f).sum().item())
        probs = F.softmax(L_f, dim=-1)
        # Numerically safe entropy
        log_probs = F.log_softmax(L_f, dim=-1)
        H = -(probs * log_probs).sum(dim=-1)         # (B,)
        entropies.append(H.mean().item())
        top1s.append(probs.amax(dim=-1).mean().item())

    return (
        nan_total / max(n_total, 1),
        float(statistics.mean(entropies)),
        float(statistics.mean(top1s)),
    )


# =====================================================================================
# Profiling kernels (the actual measured forwards)
# =====================================================================================

@torch.no_grad()
def profile_prefill(model, input_ids: torch.Tensor) -> tuple[float, torch.Tensor, object]:
    """Time one prefill forward. Returns (ms, last_logits, past_key_values)."""
    with cuda_timer() as t:
        out = model(input_ids=input_ids, use_cache=True)
    return t(), out.logits[:, -1, :].detach(), out.past_key_values


@torch.no_grad()
def profile_decode(model, next_logits: torch.Tensor, cache, n_steps: int,
                   *, do_sample: bool, temperature: float,
                   collect_health_steps: int = 0
                   ) -> tuple[float, list[torch.Tensor]]:
    """Time `n_steps` decode iterations. Returns (total_ms, sampled health-logit list).

    Greedy if not do_sample. Returns total wall ms covering all steps so the caller can
    derive per-step median later by repeating the whole call across trials.
    """
    health = []
    with cuda_timer() as t:
        for step in range(n_steps):
            if collect_health_steps > 0 and step < collect_health_steps:
                health.append(next_logits.detach().clone())
            if do_sample:
                logits = next_logits / max(temperature, 1e-5)
                probs = F.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, 1)
            else:
                next_token = next_logits.argmax(dim=-1, keepdim=True)
            out = model(input_ids=next_token, past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            next_logits = out.logits[:, -1, :]
    return t(), health


# =====================================================================================
# Main benchmark loop
# =====================================================================================

def _make_input_ids(batch_size: int, prompt_len: int, vocab_size: int,
                    device: str) -> torch.Tensor:
    """Random in-distribution prompt — vocab range, no special tokens."""
    return torch.randint(low=10, high=min(vocab_size, 50000),
                         size=(batch_size, prompt_len), device=device, dtype=torch.long)


def benchmark(model, *, config: BenchmarkConfig,
              vocab_size: Optional[int] = None,
              power_sampler=None) -> BenchmarkReport:
    """Run a full benchmark sweep. Returns a `BenchmarkReport` with all metrics."""

    if vocab_size is None:
        vocab_size = getattr(getattr(model, "config", None).get_text_config()
                             if hasattr(model.config, "get_text_config") else model.config,
                             "vocab_size", 32000)

    n_params = sum(p.numel() for p in model.parameters())
    dtype = next(model.parameters()).dtype
    dtype_bytes = dtype.itemsize
    peak_tflops, peak_bw_gbs, gpu_name = gpu_peak()

    # Architecture metadata for reporting
    gpu_arch: Optional[str] = None
    gpu_sm_version: Optional[str] = None
    gpu_memory_type: Optional[str] = None
    try:
        from reasoning_model.bench.hw_config import get_primary_gpu
        _gpu_info = get_primary_gpu()
        if _gpu_info.device_id >= 0:
            gpu_arch = _gpu_info.family.value
            gpu_sm_version = _gpu_info.sm_version
            gpu_memory_type = _gpu_info.memory_type
    except Exception:
        pass

    # Precompute architecture details for FLOPs / bytes math
    cfg = model.config
    text_cfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
    n_layers = getattr(text_cfg, "num_hidden_layers", 0)
    num_heads = getattr(text_cfg, "num_attention_heads", 0)
    num_kv_heads = getattr(text_cfg, "num_key_value_heads", num_heads)
    head_dim = getattr(text_cfg, "head_dim", None) or (
        getattr(text_cfg, "hidden_size", 0) // max(num_heads, 1)
    )
    n_layers_full = num_full_attention_layers(model)

    trials = []
    measured_window_opened = False

    for prompt_len in config.prompt_lens:
        for gen_len in config.gen_lens:
            for batch_size in config.batch_sizes:
                cell_label = f"L_p={prompt_len:>5} L_g={gen_len:>4} B={batch_size:>2}"
                print(f"[bench] {cell_label}  warming up ({config.n_warmup})...",
                      flush=True)

                # Warmup — discard
                for _ in range(config.n_warmup):
                    ids = _make_input_ids(batch_size, prompt_len, vocab_size, config.device)
                    _, nl, ca = profile_prefill(model, ids)
                    _, _ = profile_decode(model, nl, ca, max(2, gen_len // 8),
                                          do_sample=config.do_sample,
                                          temperature=config.temperature)
                    del ids, nl, ca
                torch.cuda.empty_cache() if torch.cuda.is_available() else None
                torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None

                if power_sampler is not None and not measured_window_opened:
                    power_sampler.mark_measured_begin()
                    measured_window_opened = True

                prefill_ms_list, decode_ms_per_tok_list = [], []
                ttft_ms_list, e2e_ms_list = [], []
                health_logits = []

                for trial in range(config.n_trials):
                    ids = _make_input_ids(batch_size, prompt_len, vocab_size, config.device)

                    # Prefill
                    pf_ms, last_logits, cache = profile_prefill(model, ids)

                    # First decode step alone → TTFT
                    ttft_step_ms, _ = profile_decode(
                        model, last_logits, cache, 1,
                        do_sample=config.do_sample, temperature=config.temperature,
                    )
                    ttft_ms = pf_ms + ttft_step_ms

                    # Remaining (gen_len - 1) decode steps
                    if gen_len > 1:
                        # Re-fetch the (already advanced) state by doing another decode
                        # (the previous call advanced cache, so we just continue)
                        # Simulate: do a fresh sample to get next_logits
                        with torch.no_grad():
                            next_token = (last_logits.argmax(-1, keepdim=True)
                                          if not config.do_sample
                                          else torch.multinomial(
                                              F.softmax(last_logits / max(config.temperature, 1e-5), -1), 1))
                            out = model(input_ids=next_token, past_key_values=cache, use_cache=True)
                            cache = out.past_key_values
                            cont_logits = out.logits[:, -1, :]
                        decode_total_ms, h = profile_decode(
                            model, cont_logits, cache, gen_len - 1,
                            do_sample=config.do_sample, temperature=config.temperature,
                            collect_health_steps=config.health_sample_steps if trial == 0 else 0,
                        )
                        per_tok_ms = decode_total_ms / (gen_len - 1)
                        e2e_ms = pf_ms + ttft_step_ms + decode_total_ms
                        if h:
                            health_logits.extend(h)
                    else:
                        per_tok_ms = ttft_step_ms
                        e2e_ms = ttft_ms

                    prefill_ms_list.append(pf_ms)
                    decode_ms_per_tok_list.append(per_tok_ms)
                    ttft_ms_list.append(ttft_ms)
                    e2e_ms_list.append(e2e_ms)

                    del ids, last_logits, cache

                # Aggregate
                pf_p50 = percentile(prefill_ms_list, 50)
                pf_p95 = percentile(prefill_ms_list, 95)
                tpot_p50 = percentile(decode_ms_per_tok_list, 50)
                tpot_p95 = percentile(decode_ms_per_tok_list, 95)
                ttft_p50 = percentile(ttft_ms_list, 50)
                ttft_p95 = percentile(ttft_ms_list, 95)
                e2e_p50 = percentile(e2e_ms_list, 50)
                e2e_p95 = percentile(e2e_ms_list, 95)

                # Rich statistics
                def _stats(vals: list[float]) -> dict:
                    if not vals:
                        return {k: None for k in ["mean","std","min","max","p25","p75","p99"]}
                    s = sorted(vals)
                    return {
                        "mean": statistics.mean(s),
                        "std": statistics.stdev(s) if len(s) > 1 else 0.0,
                        "min": s[0],
                        "max": s[-1],
                        "p25": percentile(s, 25),
                        "p75": percentile(s, 75),
                        "p99": percentile(s, 99),
                    }
                pf_stats = _stats(prefill_ms_list)
                tpot_stats = _stats(decode_ms_per_tok_list)
                ttft_stats = _stats(ttft_ms_list)
                e2e_stats = _stats(e2e_ms_list)

                # Throughput
                prefill_tps = (batch_size * prompt_len) / (pf_p50 / 1000.0)
                decode_tps = 1000.0 / max(tpot_p50, 1e-6)
                aggregate_tps = batch_size * decode_tps

                # Memory
                peak_vram_mb = (torch.cuda.max_memory_allocated() / 1024**2
                                if torch.cuda.is_available() else 0.0)

                # Utilization
                mfu, mbu = None, None
                if peak_tflops is not None:
                    pf_flops = estimate_forward_flops(
                        n_params, batch_size * prompt_len,
                        n_layers=n_layers, num_heads=num_heads,
                        head_dim=head_dim, seq_len_for_attn=prompt_len,
                    )
                    pf_seconds = pf_p50 / 1000.0
                    achieved_tflops = (pf_flops / pf_seconds) / 1e12
                    mfu = min(achieved_tflops / peak_tflops, 1.0)
                if peak_bw_gbs is not None:
                    bytes_per_step = estimate_decode_bytes(
                        n_params, dtype_bytes, n_layers_full,
                        num_kv_heads, head_dim, batch_size,
                    )
                    achieved_gbs = (bytes_per_step * decode_tps) / 1e9
                    mbu = min(achieved_gbs / peak_bw_gbs, 1.0)

                # Output health
                nan_rate, mean_H, mean_top1 = output_health(health_logits)

                trials.append(TrialResult(
                    prompt_len=prompt_len, gen_len=gen_len, batch_size=batch_size,
                    prefill_ms_p50=pf_p50, prefill_ms_p95=pf_p95,
                    decode_ms_per_token_p50=tpot_p50, decode_ms_per_token_p95=tpot_p95,
                    ttft_ms_p50=ttft_p50, ttft_ms_p95=ttft_p95,
                    e2e_ms_p50=e2e_p50, e2e_ms_p95=e2e_p95,
                    prefill_throughput=prefill_tps,
                    decode_throughput=decode_tps,
                    aggregate_tps=aggregate_tps,
                    peak_vram_mb=peak_vram_mb,
                    mfu_prefill=mfu, mbu_decode=mbu,
                    nan_rate=nan_rate, mean_entropy=mean_H, mean_top1_prob=mean_top1,
                    n_trials=config.n_trials, n_warmup=config.n_warmup,
                    prefill_ms_mean=pf_stats["mean"],
                    prefill_ms_std=pf_stats["std"],
                    prefill_ms_min=pf_stats["min"],
                    prefill_ms_max=pf_stats["max"],
                    prefill_ms_p25=pf_stats["p25"],
                    prefill_ms_p75=pf_stats["p75"],
                    prefill_ms_p99=pf_stats["p99"],
                    decode_ms_per_token_mean=tpot_stats["mean"],
                    decode_ms_per_token_std=tpot_stats["std"],
                    decode_ms_per_token_min=tpot_stats["min"],
                    decode_ms_per_token_max=tpot_stats["max"],
                    decode_ms_per_token_p25=tpot_stats["p25"],
                    decode_ms_per_token_p75=tpot_stats["p75"],
                    decode_ms_per_token_p99=tpot_stats["p99"],
                    ttft_ms_mean=ttft_stats["mean"],
                    ttft_ms_std=ttft_stats["std"],
                    ttft_ms_min=ttft_stats["min"],
                    ttft_ms_max=ttft_stats["max"],
                    ttft_ms_p25=ttft_stats["p25"],
                    ttft_ms_p75=ttft_stats["p75"],
                    ttft_ms_p99=ttft_stats["p99"],
                    e2e_ms_mean=e2e_stats["mean"],
                    e2e_ms_std=e2e_stats["std"],
                    e2e_ms_min=e2e_stats["min"],
                    e2e_ms_max=e2e_stats["max"],
                    e2e_ms_p25=e2e_stats["p25"],
                    e2e_ms_p75=e2e_stats["p75"],
                    e2e_ms_p99=e2e_stats["p99"],
                ))

    if power_sampler is not None:
        power_sampler.mark_measured_end()

    report = BenchmarkReport(
        model_name=type(model).__name__,
        n_params=n_params,
        dtype=str(dtype),
        device=config.device,
        gpu_name=gpu_name,
        gpu_peak_tflops=peak_tflops,
        gpu_peak_bandwidth_gb_s=peak_bw_gbs,
        config=asdict(config),
        trials=trials,
        power=(power_sampler.result() if power_sampler is not None else None),
        gpu_arch=gpu_arch,
        gpu_sm_version=gpu_sm_version,
        gpu_memory_type=gpu_memory_type,
    )

    if config.print_pretty:
        print_report(report)
    if config.output_json_path:
        with open(config.output_json_path, "w") as f:
            json.dump(_report_to_dict(report), f, indent=2)
        print(f"\n[bench] JSON report → {config.output_json_path}")

    return report


# =====================================================================================
# Reporting
# =====================================================================================

def _report_to_dict(r: BenchmarkReport) -> dict:
    d = asdict(r)
    return d


def _fmt(x, w=8, p=2):
    if x is None:
        return f"{'-':>{w}}"
    if isinstance(x, float) and not math.isfinite(x):
        return f"{'NaN':>{w}}"
    return f"{x:>{w}.{p}f}"


def print_report(r: BenchmarkReport) -> None:
    bar = "─" * 110
    print()
    print(bar)
    print(f"  Model: {r.model_name}   params={r.n_params/1e9:.3f}B   dtype={r.dtype}")
    print(f"  GPU:   {r.gpu_name}   peak_bf16={_fmt(r.gpu_peak_tflops, 6, 1)} TFLOPS"
          f"   peak_BW={_fmt(r.gpu_peak_bandwidth_gb_s, 6, 0)} GB/s")
    print(bar)
    header = (f"  {'L_p':>5} {'L_g':>4} {'B':>3} │"
              f" {'TTFT_p50':>9} {'TPOT_p50':>9} {'p95':>6} │"
              f" {'tok/s':>7} {'agg':>7} │"
              f" {'MFU%':>5} {'MBU%':>5} │"
              f" {'VRAM_MB':>7} │"
              f" {'NaN':>5} {'H':>5} {'top1':>5}")
    print(header)
    print(bar)
    for t in r.trials:
        print(f"  {t.prompt_len:>5} {t.gen_len:>4} {t.batch_size:>3} │"
              f" {_fmt(t.ttft_ms_p50, 9, 1)} {_fmt(t.decode_ms_per_token_p50, 9, 2)} {_fmt(t.decode_ms_per_token_p95, 6, 2)} │"
              f" {_fmt(t.decode_throughput, 7, 1)} {_fmt(t.aggregate_tps, 7, 1)} │"
              f" {_fmt(100*t.mfu_prefill if t.mfu_prefill is not None else None, 5, 1)}"
              f" {_fmt(100*t.mbu_decode if t.mbu_decode is not None else None, 5, 1)} │"
              f" {_fmt(t.peak_vram_mb, 7, 0)} │"
              f" {_fmt(100*t.nan_rate, 5, 2)} {_fmt(t.mean_entropy, 5, 2)} {_fmt(t.mean_top1_prob, 5, 2)}")
    print(bar)
    print("  Legend: L_p prompt_len, L_g gen_len, B batch_size."
          "  TTFT/TPOT in ms.  tok/s = 1/TPOT (per-req).  agg = B × tok/s.")
    print("          MFU = achieved TFLOPS / peak (prefill compute-bound)."
          "  MBU = achieved BW / peak HBM (decode bw-bound).")
    print("          NaN%, H = mean entropy of softmax(logits), top1 = mean argmax probability.")
    print(bar)
