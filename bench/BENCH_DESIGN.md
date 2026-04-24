# Reasoning Model Benchmarking System — First-Principles Design

```
┌─────────────────────────────────────────────────────────────────────────────────────────┐
│                    reasoning_model Benchmark & Profiling System                         │
├─────────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                         │
│  LAYER 0: HARDWARE ARCHITECTURE (NEW)                                                   │
│  ┌─────────────────────────────────────────────────────────────────────────────────┐    │
│  │  reasoning_model.bench.hw_config                                                 │    │
│  │  ─────────────────────────────────────────────────────────────────────────────  │    │
│  │  • Detect GPU family from compute capability + nvidia-smi name                  │    │
│  │  • SKU database: H100/H200 (Hopper), B200/GB200 (Blackwell), RTX 4090/5090      │    │
│  │  • Capability flags: FP8, FP4, TMA, wgmma, async_copy, CUDA graphs              │    │
│  │  • Auto-configure PyTorch Inductor / Triton / env vars per architecture         │    │
│  │  • Architecture-aware benchmark tuning: tensor sizes, GEMM dims, dtype recs     │    │
│  └─────────────────────────────────────────────────────────────────────────────────┘    │
│                                    │                                                    │
│                                    ▼                                                    │
│  LAYER 1: ORCHESTRATION (Parent Process)                                                │
│  ┌─────────────────────────────────────────────────────────────────────────────────┐    │
│  │  bench_suite.py  │  unified_report.py  │  CI/CD pipeline                        │    │
│  │  ─────────────────────────────────────────────────────────────────────────────  │    │
│  │  • Discover baseline/optimized pairs via @register_benchmark                    │    │
│  │  • Measure hardware peaks (HBM BW, compute TFLOPS, L2 BW)  →  cached JSON       │    │
│  │  • Spawn isolated subprocess per variant  (fresh Python + CUDA context)         │    │
│  │  • Timeout escalation:  SIGTERM  →  5s grace  →  SIGKILL  (process group)       │    │
│  └─────────────────────────────────────────────────────────────────────────────────┘    │
│                                    │                                                    │
│                                    │  JSON IPC over stdin / stdout                        │
│                                    │  {module, class, harness_config, profiling_cfg}      │
│                                    ▼                                                    │
│  LAYER 2: SUBPROCESS RUNNER                                                             │
│  ┌─────────────────────────────────────────────────────────────────────────────────┐    │
│  │  reasoning_model.bench.runner.py                                                 │    │
│  │  ─────────────────────────────────────────────────────────────────────────────  │    │
│  │  • Auto-configure PyTorch for detected GPU (Inductor, Triton, env vars)         │    │
│  │  • Deserialize benchmark class  (registry lookup → dynamic import)               │    │
│  │  • benchmark.setup()        → build model / engine                               │    │
│  │  • perf.benchmark(model)    → run (prompt×gen×batch) sweep with CUDA events      │    │
│  │  • benchmark.teardown(model) → empty_cache, reset_peak_memory_stats              │    │
│  └─────────────────────────────────────────────────────────────────────────────────┘    │
│                                    │                                                    │
│                    ┌───────────────┼───────────────┐                                    │
│                    │               │               │                                    │
│                    ▼               ▼               ▼                                    │
│  LAYER 3: PROFILING TOOLS (optionally wrap perf.benchmark)                              │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐                                     │
│  │ PyTorch     │  │ Nsight      │  │ Nsight      │                                     │
│  │ Profiler    │  │ Systems     │  │ Compute     │                                     │
│  │ ─────────── │  │ ─────────── │  │ ─────────── │                                     │
│  │ • Op-level  │  │ • System-   │  │ • Kernel-   │                                     │
│  │   traces    │  │   wide      │  │   level HW  │                                     │
│  │ • Chrome    │  │   timeline  │  │   metrics   │                                     │
│  │   trace JSON│  │ • CUDA API  │  │ • SM        │                                     │
│  │ • torch.    │  │   + kernels │  │   occupancy │                                     │
│  │   compile   │  │ • NVTX      │  │ • Memory    │                                     │
│  │   graph     │  │   ranges    │  │   throughput│                                     │
│  │   breaks    │  │ • CPU-GPU   │  │ • Register  │                                     │
│  │             │  │   sync      │  │   pressure  │                                     │
│  │             │  │   points    │  │ • Instruction│                                    │
│  │             │  │             │  │   mix       │                                     │
│  └──────┬──────┘  └──────┬──────┘  └──────┬──────┘                                     │
│         │                │                │                                            │
│         ▼                ▼                ▼                                            │
│  *_torch_trace.json  *.nsys-rep      *.ncu-rep                                         │
│  (Chrome/Perfetto)   (nsys-ui)       (ncu-ui)                                          │
│                                                                                         │
├─────────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                         │
│  TRAINING KERNEL OPTIMIZATION  —  What kernel engineers use DAILY                      │
│  ═══════════════════════════════════════════════════════════════════════════════════    │
│                                                                                         │
│  PRIMARY TOOL:  Nsight Compute (ncu)                                                   │
│  ┌─────────────────────────────────────────────────────────────────────────────────┐    │
│  │  Typical daily workflow for custom CUDA / Triton kernel development:            │    │
│  │                                                                                 │    │
│  │  Step 1 ── Identify target kernel                                               │    │
│  │     └─► PyTorch Profiler flamegraph  →  find op consuming >10 % step time     │    │
│  │                                                                                 │    │
│  │  Step 2 ── Profile kernel in isolation with ncu                                 │    │
│  │     ncu --kernel-name regex:my_kernel__.*                                       │    │
│  │         --metrics gpu__time_duration.avg,                                       │    │
│  │                 sm__throughput.avg.pct_of_peak_sustained_elapsed,               │    │
│  │                 sm__warps_active.avg.pct_of_peak_sustained_active,              │    │
│  │                 l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,                 │    │
│  │                 l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum                  │    │
│  │                                                                                 │    │
│  │  Step 3 ── Optimize based on ncu metrics                                        │    │
│  │     ┌────────────────────────┬──────────────────────────────────────────────┐   │    │
│  │     │ Symptom (ncu metric)   │ Remediation                                  │   │    │
│  │     ├────────────────────────┼──────────────────────────────────────────────┤   │    │
│  │     │ SM occupancy < 60 %    │ Reduce registers or shared memory per block  │   │    │
│  │     │ Memory throughput low  │ Coalesce loads, vectorize (float4), use TMA  │   │    │
│  │     │ High util but low IPC  │ Divergence → warp-specialize branches        │   │    │
│  │     │ L1/L2 miss rate high   │ Change tile size, use shared mem for reuse   │   │    │
│  │     │ Instruction replay     │ Avoid predicated shared mem access           │   │    │
│  │     └────────────────────────┴──────────────────────────────────────────────┘   │    │
│  │                                                                                 │    │
│  │  Step 4 ── Verify in full training step with nsys                               │    │
│  │     • Ensure kernel launch overhead is hidden by CPU prefetch                   │    │
│  │     • Confirm multi-stream overlap (data loader H2D ∥ compute)                  │    │
│  │     • Check no `cudaDeviceSynchronize` bubbles from allocator                   │    │
│  └─────────────────────────────────────────────────────────────────────────────────┘    │
│                                                                                         │
│  SECONDARY for training:  Nsight Systems (nsys)                                        │
│  • Full-step timeline to expose idle GPU gaps between forward / backward / optimizer   │
│  • NVLink / PCIe bandwidth verification for multi-GPU tensor-parallel training         │
│  • CPU-side dataloader stall detection (pages not pinned, too many workers)            │
│                                                                                         │
├─────────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                         │
│  INFERENCE OPTIMIZATION  —  What serving engineers use DAILY                           │
│  ═══════════════════════════════════════════════════════════════════════════════════    │
│                                                                                         │
│  PRIMARY TOOL:  Nsight Systems (nsys)                                                  │
│  ┌─────────────────────────────────────────────────────────────────────────────────┐    │
│  │  Typical daily workflow for LLM serving latency optimization:                   │    │
│  │                                                                                 │    │
│  │  Step 1 ── Capture end-to-end request timeline                                  │    │
│  │     nsys profile -t cuda,nvtx,osrt,cublas,cudnn                                 │    │
│  │                  --python-sampling=true --cudabacktrace=true                    │    │
│  │                                                                                 │    │
│  │  Step 2 ── Analyze timeline (nsys-ui or nsys stats)                             │    │
│  │     ┌────────────────────┬──────────────────────────────────────────────────┐   │    │
│  │     │ Phase              │ What to look for                                 │   │    │
│  │     ├────────────────────┼──────────────────────────────────────────────────┤   │    │
│  │     │ PREFILL            │ Long GEMM kernels saturating SMs                 │   │    │
│  │     │ (first pass)       │ → Compute-bound; MFU denominator                 │   │    │
│  │     │                    │ → Check tensor-core utilization via nsys ranges  │   │    │
│  │     ├────────────────────┼──────────────────────────────────────────────────┤   │    │
│  │     │ DECODE             │ Many tiny kernel launches + weight loading       │   │    │
│  │     │ (per token)        │ → Memory-bandwidth-bound; MBU denominator        │   │    │
│  │     │                    │ → HBM read throughput is the bottleneck          │   │    │
│  │     ├────────────────────┼──────────────────────────────────────────────────┤   │    │
│  │     │ BETWEEN TOKENS     │ CPU spikes / gaps on the timeline                │   │    │
│  │     │                    │ → torch.cuda.synchronize, GIL, Python overhead   │   │    │
│  │     │                    │ → THIS is why nsys is PRIMARY for inference      │   │    │
│  │     ├────────────────────┼──────────────────────────────────────────────────┤   │    │
│  │     │ CUDA GRAPHS        │ Flat CPU line (no launch overhead between steps) │   │    │
│  │     │ (if enabled)       │ → If you see CPU work, graph capture failed      │   │    │
│  │     ├────────────────────┼──────────────────────────────────────────────────┤   │    │
│  │     │ BATCHING           │ Overlapping streams for different requests       │   │    │
│  │     │ (continuous batch) │ → nsys shows if batching actually overlaps       │   │    │
│  │     └────────────────────┴──────────────────────────────────────────────────┘   │    │
│  │                                                                                 │    │
│  │  Step 3 ── Optimize based on timeline diagnosis                                 │    │
│  │     • TTFT too high  →  Fuse prefill ops, FlashAttention, bigger batch          │    │
│  │     • TPOT too high  →  StaticCache + torch.compile, zero-CPU-sync decode loop  │    │
│  │     • Gaps between   →  CUDA graphs, eliminate dynamo guards, remove            │    │
│  │       tokens            cudaEventQuery / deviceSynchronize calls                │    │
│  │     • HBM saturated  →  INT8/FP8 weight quant, smaller model, more GPUs         │    │
│  └─────────────────────────────────────────────────────────────────────────────────┘    │
│                                                                                         │
│  SECONDARY for inference:                                                               │
│                                                                                         │
│  PyTorch Profiler                                                                       │
│  • torch.compile graph breaks  →  shown as "eager" ops in trace                       │
│  • Dynamo guard evaluation overhead between decode steps                               │
│  • Operator fallback to eager mode (e.g. DynamicCache causing recompiles)              │
│                                                                                         │
│  Nsight Compute (ncu) — used SPARINGLY for inference                                   │
│  • Decode is memory-bound; ncu SM metrics rarely help because bottleneck is HBM        │
│  • Useful only when optimizing a specific prefill kernel (e.g. custom attention)       │
│  • Occasionally: verify fp8/INT8 GEMM kernel efficiency vs theoretical peak            │
│                                                                                         │
│  perf.py Metrics (MFU / MBU)                                                            │
│  • MFU  = achieved_FLOPS / measured_peak_FLOPS                                        │
│  │       → Tells you if prefill needs better kernels or more batch size              │
│  • MBU  = achieved_GB/s / measured_peak_GB/s                                          │
│  │       → Tells you if decode needs quantization or better weight layout            │
│  • If MBU > 90 % but TPOT still too high → you need more hardware or smaller model    │
│                                                                                         │
└─────────────────────────────────────────────────────────────────────────────────────────┘
```

## Origin

This design adapts the production benchmarking architecture from
[AI Performance Engineering (DeepWiki)](https://deepwiki.com/cfregly/ai-performance-engineering/4-benchmarking-system)
to the `@reasoning_model` inference stack, with a dedicated hardware-architecture
detection layer inspired by
[DeepWiki Hardware Architecture & Configuration](https://deepwiki.com/cfregly/ai-performance-engineering/3-hardware-architecture-and-configuration).

---

## 0. Hardware Architecture Layer (New)

### 0.1 Why a Hardware Layer?

The original `perf.py` hard-codes GPU specs in a `GPU_SPECS` dict.  This breaks
when:
- A new SKU appears (e.g. RTX 5090, B300) — code must change.
- A driver update changes achievable bandwidth — table is stale.
- We run on a GPU with a slightly different marketing name — lookup misses.
- We want architecture-specific optimizations (PyTorch Inductor settings,
  Triton compute-capability, environment variables) — there is no place to put
  them.

**Solution**: `reasoning_model.bench.hw_config` provides:
1. **Detection** — identify architecture family from compute capability.
2. **SKU database** — theoretical peaks for known GPUs (H100, H200, B200, etc.).
3. **Capability flags** — FP8, FP4, TMA, wgmma, async copy, etc.
4. **Auto-configuration** — apply optimal PyTorch / Inductor / Triton / CUDA
   settings per architecture.
5. **Benchmark tuning** — optimal tensor sizes and GEMM dimensions for peak
   measurement (HBM3 needs 512 MiB to saturate; GDDR6X needs 128 MiB).

### 0.2 Supported Architectures

| GPU | Family | CC | Memory | bf16 TFLOPS | HBM BW | FP8 | FP4 | TMA |
|---|---|---|---|---|---|---|---|---|
| H100 SXM | Hopper | 9.0 | HBM3 | 989 | 3350 GB/s | ✅ | ❌ | ✅ |
| H200 | Hopper | 9.0 | HBM3e | 989 | 4800 GB/s | ✅ | ❌ | ✅ |
| B200 | Blackwell | 10.0 | HBM3e | 2250 | 8000 GB/s | ✅ | ✅ | ✅ |
| GB200 | Blackwell | 10.0 | HBM3e | 2500 | 8000 GB/s | ✅ | ✅ | ✅ |
| RTX 4090 | Ada | 8.9 | GDDR6X | 165 | 1008 GB/s | ❌ | ❌ | ❌ |
| RTX 5090 | Grace-Blackwell | 12.0/12.1 | GDDR7 | 290 | 1792 GB/s | ✅ | ✅ | ✅ |
| A100 SXM | Ampere | 8.0 | HBM2e | 312 | 2039 GB/s | ❌ | ❌ | ❌ |
| RTX 3090 | Ampere | 8.6 | GDDR6X | 142 | 936 GB/s | ❌ | ❌ | ❌ |

### 0.3 Architecture-Specific Optimizations Applied

| Family | Inductor GEMM backends | CUTLASS | CUDA graphs | Env vars | Notes |
|---|---|---|---|---|---|
| Hopper | CUTLASS,TRITON,ATEN | all | trees+graphs | `PYTORCH_ALLOC_CONF=expandable_segments:True` | FP8 native, wgmma, TMA |
| Blackwell | CUTLASS,TRITON,ATEN | all | trees+graphs | same + `max_autotune=True` | FP4/FP8, TMA v2 |
| Grace-Blackwell | same as Blackwell | all | trees+graphs | `CUDA_MANAGED_FORCE_DEVICE_ALLOC=1` | Unified memory via C2C |
| Ada | TRITON,ATEN | — | trees+graphs | `expandable_segments:True,max_split_size_mb:512` | Fast GDDR6X, smaller L2 |
| Ampere | TRITON,ATEN | — | trees+graphs | same as Ada | Mature, stable Triton |

### 0.4 Measurement Strategy per Architecture

Different memory subsystems need different test tensor sizes to reach
steady-state bandwidth:

| Memory type | BW test tensor | GEMM dim range | Rationale |
|---|---|---|---|
| HBM3 / HBM3e | 512 MiB | 4096 – 16384 | Very wide bus, needs large working set |
| HBM2e | 256 MiB | 2048 – 8192 | Wide but slightly lower capacity |
| GDDR6X / GDDR7 | 256 MiB | 2048 – 8192 | Narrower bus, saturates earlier |
| GDDR6 | 128 MiB | 2048 – 8192 | Lower BW, smaller optimal working set |

---

## 1. What Is a Benchmark? (First Principles)

A benchmark is a **controlled experiment** that measures the performance of a
system under known inputs and reports the result with quantified uncertainty.

For an autoregressive LM this means:

1. **Fixed workload**: known `(prompt_len, gen_len, batch_size)`.
2. **Isolated execution**: no other work on the GPU, clean memory state.
3. **Repeated measurement**: enough trials to estimate variance.
4. **Ground-truth reference**: hardware peak so we can say "we achieved X % of
   what is theoretically possible".
5. **Diagnosability**: when a number is bad, we can find out why.

---

## 2. Why the Existing Tools Are Insufficient

`reasoning_model.perf.benchmark()` is already better than most ad-hoc scripts:
- GPU-side timing via `torch.cuda.Event`.
- MFU / MBU against theoretical peaks.
- Power sampling.
- Pretty tables + JSON.

But it lacks four properties that separate a "script" from a "system":

| Missing Property | Consequence | DeepWiki Solution |
|---|---|---|
| **No subprocess isolation** | OOM in cell #3 kills the whole 4-hour sweep. CUDA state leaks across variants. | Run every benchmark in a fresh subprocess. |
| **No timeout protection** | A `torch.compile` hang or bad cache config blocks forever. | SIGTERM → SIGKILL escalation with configurable timeouts. |
| **No profiling integration** | "Why is TPOT 2× slower?" requires manual `nsys` invocation. | Auto-wrap with nsys/ncu/torch.profiler, extract metrics. |
| **Hard-coded GPU specs** | New GPU → edit `GPU_SPECS` table. Driver update → stale targets. | Measure bandwidth & compute on *this* machine at runtime. |
| **No auto-discovery** | Every new engine variant needs a new CLI flag and manual wiring. | Discover classes implementing a protocol; pair baseline/optimized automatically. |
| **No architecture config** | H100 and RTX 4090 use the same PyTorch settings → suboptimal kernels. | Auto-detect family, apply Inductor/Triton/env settings per arch. |

---

## 3. First-Principles Reasoning for Each Subsystem

### 3.1 Hardware Architecture Detection

**Principle**: "You cannot optimize what you do not understand."

PyTorch's `torch.cuda.get_device_name()` returns a marketing string that changes
between driver versions.  The only stable identifier is `major`/`minor` compute
capability (e.g. 9.0 = Hopper, 10.0 = Blackwell).

**Therefore**: we detect architecture in three stages:
1. Compute capability → family (Hopper, Blackwell, Ada, Ampere).
2. Fuzzy regex on `nvidia-smi` name → specific SKU (H100 SXM vs H100 PCIe).
3. SKU table → theoretical peaks, memory type, capability flags.

If the GPU is unknown, we still get the family from CC and can apply safe
family-level defaults.  Dynamic measurement then provides the actual peaks.

### 3.2 Subprocess Isolation

**Principle**: GPU memory and Python interpreter state are process-scoped.

- PyTorch CUDA allocator caches memory within the process.
- `torch.compile` Dynamo state, FX graphs, and Triton caches accumulate.
- A segfault in a custom kernel (e.g. `causal_conv1d`) crashes the whole
  interpreter.
- Python threads cannot be forcefully killed; a hung `matmul` blocks the GIL.

**Therefore**: every distinct benchmark variant must run in its own OS process,
launched via `subprocess.Popen`, with a simple JSON IPC protocol over stdin/stdout.
The parent process retains the ability to `kill()` the child.

### 3.3 Timeout Hierarchy

**Principle**: Any non-terminating experiment is indistinguishable from a failed
experiment, and in production we cannot wait forever.

| Level | Default | Rationale |
|---|---|---|
| Benchmark | 120 s | LLM inference on a 0.8B model with 128-tok prompt + 256-tok gen takes <5 s. 120 s is 20× headroom. |
| Profiling (nsys) | 300 s | Tracing adds 2-5× overhead. |
| Profiling (ncu) | 600 s | Kernel replay can be 10× slower. |
| Full suite | 14400 s (4 h) | Overnight CI constraint. |

**Kill strategy**: `SIGTERM` → wait 5 s → `SIGKILL`.  
On Linux we use `preexec_fn=os.setsid` so the signal goes to the whole process
group (catches profiler child processes too).

### 3.4 Dynamic Hardware Baselines

**Principle**: "50 % MBU" is meaningless if the denominator is wrong.

Hard-coded tables assume:
- Exact SKU strings from `nvidia-smi` (they change between driver versions).
- Published datasheets (often theoretical, not achievable in practice).

**Therefore**: before any benchmark suite runs, we measure:
1. **HBM bandwidth** with a large tensor copy (`dst.copy_(src)`) — this is the
   *achievable* bandwidth, not the datasheet number.
2. **Compute TFLOPS** with a large `matmul` in the target dtype (bf16/fp16).
3. **L2 bandwidth** with small tensor operations.

These become the denominators for MFU and MBU. If a GPU is not recognized, we
still get accurate utilization numbers.

### 3.5 Benchmark Protocol

**Principle**: Decouple "what to run" from "how to run it".

The deepwiki protocol is:
- `setup()` → allocate model, data.
- `benchmark_fn()` → the hot loop.
- `teardown()` → free resources.
- `get_config()` → iterations, timeouts.
- `validate_result()` → correctness check.

For LLM inference we adapt this slightly:
- `setup()` → build model / engine, return it.
- `get_sweep_config()` → `BenchmarkConfig` (prompt_lens, gen_lens, batch_sizes, trials, warmup).
- `run()` → call `reasoning_model.perf.benchmark()` with the model and config.
- `teardown()` → delete model, empty CUDA cache.
- `validate_result()` → inspect JSON report for NaN rate, entropy bounds.

### 3.6 Discovery & Pairing

**Principle**: Baseline/optimized comparisons are the *point* of optimization work.

In deepwiki, benchmarks live in chapter directories as `baseline_*.py` /
`optimized_*.py`.  In reasoning_model, variants are engine configs:

| Baseline | Optimized | What it tests |
|---|---|---|
| eager + DynamicCache | torch.compile + StaticCache | Compilation + cache optimization |
| bf16 | fp8 (if supported) | Quantization speedup |
| Qwen3.5 dense | Qwen3.5 MoE | Architecture efficiency |
| Standard engine | OptimizedGemma4InferenceEngine | End-to-end engine optimization |

Discovery scans a registry (e.g. `bench/registry/`) or a package namespace for
classes tagged with `@register_benchmark(name="...", baseline="...")`.

### 3.7 Profiling Integration

**Principle**: Latency answers *how fast*; profiling answers *why*.

We integrate three profilers with graceful degradation:

1. **PyTorch Profiler** (always available): op-level Chrome trace.
2. **Nsight Systems** (if `nsys` in PATH): system-wide CUDA kernel + NVTX trace.
3. **Nsight Compute** (if `ncu` in PATH): per-kernel HW metrics (occupancy, throughput).

Profiling outputs are saved to `bench/profiles/<variant>/<timestamp>/`.

### 3.8 Reporting

**Principle**: A benchmark result that cannot be communicated is useless.

We generate two artifacts:
1. **JSON** (`results/<suite>/<timestamp>.json`) — machine-readable, CI-parseable.
2. **Markdown** (`results/<suite>/<timestamp>.md`) — human-readable with tables,
   speedups, and embedded PNG charts.

Key metric: **speedup** = baseline_metric / optimized_metric (for latency) or
optimized_metric / baseline_metric (for throughput).

---

## 4. Architecture

```
reasoning_model/
├── perf.py                 (updated: dynamic peaks, arch metadata, richer stats)
├── perf_power.py           (unchanged)
├── bench/
│   ├── __init__.py         Public API exports (InferenceBenchmark, Harness, etc.)
│   ├── hw_config.py        GPU detection, SKU db, arch-specific tuning
│   ├── protocol.py         Benchmark ABC + config + register_benchmark decorator
│   ├── peak.py             Single-GPU peak measurement (HBM, compute, L2)
│   ├── harness.py          BenchmarkHarness (subprocess isolation, timeout, profiling)
│   ├── runner.py           Subprocess entry point (reads JSON from stdin)
│   ├── discovery.py        find_benchmarks(), pair_variants(), built-ins
│   ├── compare.py          diff reports, compute speedups
│   ├── report.py           Markdown + chart generation
│   ├── registry/
│   │   └── builtins.py     Built-in smoke-test benchmarks (gemma4-eager, compiled)
│   │
│   └── distributed/        ← NEW: multi-GPU benchmarking subsystem
│       ├── dist_comm.py    NCCL micro-benchmarks (all-reduce, all-gather, p2p)
│       ├── dist_peak.py    NVLink / IB / H2D peak bandwidth + NCCL saturation
│       ├── dist_harness.py torchrun launcher + robust JSON stdout extraction
│       ├── dist_inference_bench.py  TP/PP inference scaling (torchrun module)
│       └── dist_runner.py  (optional) generic distributed benchmark entrypoint
│
├── engine/
│   ├── distributed.py      TensorParallel & PipelineParallel inference engines
│   └── ...
│
└── cli/
    ├── bench_suite.py      Single-GPU: Detect → Configure → Run → Compare → Report
    └── bench_dist.py       Multi-GPU:  comm | peak | inference --nproc N
```

### Single-GPU Execution Flow

1. `bench_suite.py` detects GPU via `hw_config.detect_gpu()`.
2. `bench_suite.py` calls `discovery.find_benchmarks()`.
3. For each paired (baseline, optimized) group:
   a. `peak.measure_peaks()` measures hardware peaks once (architecture-aware).
   b. `harness.run(baseline)` → subprocess → `runner.py` auto-configures PyTorch
      for detected GPU → `perf.benchmark()` → JSON.
   c. `harness.run(optimized)` → same.
   d. `compare.diff(baseline_report, optimized_report)` → speedups.
4. Aggregator writes suite-level JSON + Markdown.

### Multi-GPU Execution Flow

1. `bench_dist.py` builds a `torchrun` command with `--nproc_per_node=N`.
2. `dist_harness.py` launches the torchrun subprocess, captures stdout.
3. Inside torchrun:
   a. Each rank calls `dist.init_process_group('nccl')`.
   b. Ranks build local model shards (TP/PP) or run NCCL ops (comm benchmark).
   c. Rank 0 gathers results via `dist.gather_object()`.
   d. Rank 0 prints JSON report to stdout.
4. `dist_harness.py` extracts JSON from stdout (handles torchrun log noise).
5. `bench_dist.py` pretty-prints summary and writes JSON artifact.

---

## 4.5 Distributed & Multi-GPU Benchmarking Architecture

```
┌─────────────────────────────────────────────────────────────────────────────────────────┐
│              Distributed Training / Inference Benchmarking Architecture                   │
├─────────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                         │
│  SINGLE NODE  (8× GPU, NVLink)                                                          │
│  ┌─────────────────────────────────────────────────────────────────────────────────┐    │
│  │  Node 0                                                                          │    │
│  │  ┌─────┐ ┌─────┐ ┌─────┐ ┌─────┐ ┌─────┐ ┌─────┐ ┌─────┐ ┌─────┐             │    │
│  │  │GPU 0│↔│GPU 1│↔│GPU 2│↔│GPU 3│↔│GPU 4│↔│GPU 5│↔│GPU 6│↔│GPU 7│  NVLink mesh │    │
│  │  └──┬──┘ └──┬──┘ └──┬──┘ └──┬──┘ └──┬──┘ └──┬──┘ └──┬──┘ └──┬──┘  (900 GB/s)  │    │
│  │     └───────┴───────┴───────┴───────┴───────┴───────┴───────┘                  │    │
│  │                              │                                                      │    │
│  │                         NVSwitch (full bisection)                                  │    │
│  └─────────────────────────────────────────────────────────────────────────────────┘    │
│                                    │                                                    │
│                                    │  InfiniBand / RoCE (multi-node)                     │
│                                    ▼                                                    │
│  MULTI-NODE CLUSTER                                                                     │
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐                                 │
│  │   Node 0    │◄──►│   Node 1    │◄──►│   Node 2    │  ...                            │
│  │  (8× GPU)   │    │  (8× GPU)   │    │  (8× GPU)   │                                 │
│  └─────────────┘    └─────────────┘    └─────────────┘                                 │
│       IB NIC            IB NIC            IB NIC                                        │
│  (200-400 Gb/s)     (200-400 Gb/s)     (200-400 Gb/s)                                   │
│                                                                                         │
├─────────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                         │
│  PARALLELISM STRATEGIES — Where the bottleneck moves                                    │
│  ═══════════════════════════════════════════════════════════════════════════════════    │
│                                                                                         │
│  ┌─────────────────────────────────────────────────────────────────────────────────┐    │
│  │  Data Parallel (DP) / ZeRO / FSDP                                                │    │
│  │  ─────────────────────────────────────────────────────────────────────────────  │    │
│  │  • Each GPU holds full model replica (or sharded params/grads/opt states)       │    │
│  │  • Forward/backward independent per GPU; gradients all-reduced at boundary      │    │
│  │  • COMMUNICATION: all-reduce (ring or tree algorithm)                           │    │
│  │  • BENCHMARK: measure all-reduce bus BW vs msg_size; overlap with backward      │    │
│  │  • BOTTLENECK: When batch_size/GPU is too small, comm/compute ratio worsens     │    │
│  │  • OVERLAP STRATEGY: Bucket all-reduce + hook into backward pass (PyTorch DDP)  │    │
│  └─────────────────────────────────────────────────────────────────────────────────┘    │
│                                    │                                                    │
│                                    ▼                                                    │
│  ┌─────────────────────────────────────────────────────────────────────────────────┐    │
│  │  Tensor Parallel (TP) — intra-node, within NVSwitch domain                       │    │
│  │  ─────────────────────────────────────────────────────────────────────────────  │    │
│  │  • Each transformer layer is SHARDED across GPUs (column-parallel + row-parallel)│    │
│  │  • Q/K/V projection:  input full → weight sharded on output dim → all-gather    │    │
│  │  • Attention output:  input sharded → weight sharded on input dim → all-reduce  │    │
│  │  • MLP:  2× all-reduce per layer (up-proj column-parallel, down-proj row-parallel)│   │
│  │  • COMMUNICATION: all-reduce + all-gather (VERY frequent, small tensors)        │    │
│  │  • BENCHMARK: TP MLP micro-benchmark (hidden→intermediate→hidden) on N GPUs     │    │
│  │  • BOTTLENECK: All-reduce latency dominates when seq_len is small (decode)      │    │
│  │  • OVERLAP STRATEGY: None — TP comm is on the critical path; must hide in GEMM  │    │
│  └─────────────────────────────────────────────────────────────────────────────────┘    │
│                                    │                                                    │
│                                    ▼                                                    │
│  ┌─────────────────────────────────────────────────────────────────────────────────┐    │
│  │  Pipeline Parallel (PP) — inter-layer, across NVLink or IB                       │    │
│  │  ─────────────────────────────────────────────────────────────────────────────  │    │
│  │  • Model layers divided into STAGES; each stage on 1 GPU (or 1 TP group)        │    │
│  │  • Forward:  Stage 0 → send/recv activations → Stage 1 → ... → Stage N          │    │
│  │  • Backward: Stage N → send/recv grads → Stage N-1 → ... → Stage 0              │    │
│  │  • COMMUNICATION: p2p send/recv (activations and gradients)                     │    │
│  │  • BENCHMARK: Pipeline bubble ratio = idle_time / step_time                     │    │
│  │  • BOTTLENECK: Pipeline bubbles when micro-batch count < num_stages             │    │
│  │  • OVERLAP STRATEGY: Interleaved schedule (1F1B, ZB1P) overlaps comm with comp  │    │
│  └─────────────────────────────────────────────────────────────────────────────────┘    │
│                                    │                                                    │
│                                    ▼                                                    │
│  ┌─────────────────────────────────────────────────────────────────────────────────┐    │
│  │  Sequence Parallel (SP) — companion to TP, shards sequence dimension             │    │
│  │  ─────────────────────────────────────────────────────────────────────────────  │    │
│  │  • After attention: dropout/LN layers run on SHARDED sequence chunks            │    │
│  │  • Reduces activation memory by ~1/TP_size without extra communication          │    │
│  │  • COMMUNICATION: all-gather for LayerNorm stats (minimal)                      │    │
│  │  • BENCHMARK: Activation memory reduction vs throughput tradeoff                │    │
│  └─────────────────────────────────────────────────────────────────────────────────┘    │
│                                                                                         │
├─────────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                         │
│  DISTRIBUTED BENCHMARKING HARNESS                                                       │
│  ═══════════════════════════════════════════════════════════════════════════════════    │
│                                                                                         │
│  ┌─────────────────────────────────────────────────────────────────────────────────┐    │
│  │  Parent Process (bench_dist.py)                                                  │    │
│  │  ─────────────────────────────────────────────────────────────────────────────  │    │
│  │  • Reads CLI: --nproc_per_node, --nnodes, --parallelism (tp/pp/dp)              │    │
│  │  • Builds torchrun command:                                                      │    │
│  │    torchrun --nproc_per_node=N --nnodes=M --master_addr=... -m module           │    │
│  │  • Captures stdout from rank 0 (contains aggregated JSON)                       │    │
│  │  • Timeout: SIGTERM → SIGKILL on torchrun process group                         │    │
│  └─────────────────────────────────────────────────────────────────────────────────┘    │
│                                    │                                                    │
│                                    │  torchrun spawns N worker processes                │
│                                    ▼                                                    │
│  ┌─────────────────────────────────────────────────────────────────────────────────┐    │
│  │  Rank 0 (coordinator)    Rank 1 ...    Rank N-1                                  │    │
│  │  • init_process_group(backend='nccl')                                           │    │
│  │  • Each rank builds local model shard (TP/PP/DP)                                │    │
│  │  • barrier() to ensure all ranks ready                                          │    │
│  │  • Run benchmark sweep                                                          │    │
│  │  • Rank 0 gathers results via dist.gather_object()                              │    │
│  │  • Rank 0 computes scaling efficiency = dist_tput / (N × single_tput)           │    │
│  │  • Rank 0 prints JSON report to stdout                                          │    │
│  └─────────────────────────────────────────────────────────────────────────────────┘    │
│                                                                                         │
├─────────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                         │
│  DISTRIBUTED PROFILING — What to use and when                                         │
│  ═══════════════════════════════════════════════════════════════════════════════════    │
│                                                                                         │
│  ┌─────────────────────────────────────────────────────────────────────────────────┐    │
│  │  TRAINING on large clusters                                                      │    │
│  │  ─────────────────────────────────────────────────────────────────────────────  │    │
│  │                                                                                 │    │
│  │  Nsight Systems (nsys) — MULTI-PROCESS, MULTI-GPU                               │    │
│  │  • nsys profile --trace=nvtx,cuda,osrt,mpi,nccl  --sample=process-tree          │    │
│  │  • Global timeline showing ALL ranks simultaneously                             │    │
│  │  • Identify:                                                                    │    │
│  │    - Load imbalance (one rank finishes backward early → idle bubble)            │    │
│  │    - NCCL kernel launch gaps (CPU thread starvation)                            │    │
│  │    - All-reduce not overlapping with compute (comm on critical path)            │    │
│  │    - H2D/D2H copies blocking GPU (pin-memory, non-blocking)                     │    │
│  │                                                                                 │    │
│  │  Nsight Compute (ncu) — SINGLE-GPU, KERNEL-ISOLATED                             │    │
│  │  • Still the PRIMARY tool for kernel engineers, but run on ONE rank at a time   │    │
│  │  • Use in conjunction with nsys: nsys tells you WHICH kernel is slow,           │    │
│  │    ncu tells you WHY (occupancy, register pressure, mem throughput)             │    │
│  │                                                                                 │    │
│  │  PyTorch Profiler — DISTRIBUTED WITH torch.profiler                             │    │
│  │  • Use `with torch.profiler.profile(..., with_flops=True)` on rank 0            │    │
│  │  • Chrome trace shows op-level timeline WITH communication ops (nccl:...)       │    │
│  │  • Detect: repeated all-reduce, unnecessary communication, graph breaks         │    │
│  │                                                                                 │    │
│  │  COMM MICRO-BENCHMARKS (dist_comm.py) — BASELINE EVERY RUN                      │    │
│  │  • all-reduce bus BW vs msg_size  →  identifies network health                  │    │
│  │  • all-gather / reduce-scatter    →  verifies NCCL tree/ring algorithm choice  │    │
│  │  • p2p bandwidth matrix           →  detects broken NVLink / IB links           │    │
│  │  • Compare measured NCCL BW vs theoretical:                                     │    │
│  │    NVLink 4.0: ~900 GB/s uni-dir  →  expect ~450-600 GB/s bus BW all-reduce     │    │
│  │    IB NDR400: ~50 GB/s uni-dir   →  expect ~25-35 GB/s bus BW all-reduce        │    │
│  └─────────────────────────────────────────────────────────────────────────────────┘    │
│                                                                                         │
│  ┌─────────────────────────────────────────────────────────────────────────────────┐    │
│  │  INFERENCE on large clusters                                                     │    │
│  │  ─────────────────────────────────────────────────────────────────────────────  │    │
│  │                                                                                 │    │
│  │  Nsight Systems (nsys) — MULTI-PROCESS TP/PP TIMELINE                           │    │
│  │  • PRIMARY tool for distributed inference optimization                            │    │
│  │  • Shows:                                                                       │    │
│  │    - TP all-reduce latency between decode steps (critical for TPOT)             │    │
│  │    - PP send/recv time (should be << compute time; if not, network bound)       │    │
│  │    - Load imbalance across PP stages (some stages finish faster → bubble)       │    │
│  │    - CUDA graph replay on ALL ranks (flat CPU timeline = success)               │    │
│  │  • NVTX ranges per rank allow filtering by rank in nsys-ui                      │    │
│  │                                                                                 │    │
│  │  PyTorch Profiler — COMPILE & GRAPH BREAK DETECTION                             │    │
│  │  • torch.compile with `fullgraph=True` is harder in TP because all-reduce        │    │
│  │    ops can cause graph breaks if not properly handled                             │    │
│  │  • Profile shows recompilation triggers across ranks (must be identical!)       │    │
│  │                                                                                 │    │
│  │  Nsight Compute (ncu) — RARELY USED for inference                               │    │
│  │  • Only when developing a custom TP all-reduce kernel or fused attention        │    │
│  │  • Decode is memory-bound across all GPUs; ncu SM metrics don't help            │    │
│  │                                                                                 │    │
│  │  SCALING EFFICIENCY METRICS (dist_inference_bench.py)                           │    │
│  │  • strong_scaling_efficiency = throughput_N_gpu / (N × throughput_1_gpu)        │    │
│  │    - TP: 2 GPUs → expect 1.6-1.8× (not 2×) because of all-reduce overhead       │    │
│  │    - PP: 4 GPUs → expect 3.0-3.5× if micro-batches >> stages, else worse        │    │
│  │  • comm_overhead = time_comm / time_step                                        │    │
│  │    - Target: < 10 % for training, < 20 % for inference                          │    │
│  │  • bubble_ratio = idle_time / step_time  (PP only)                              │    │
│  │    - Target: < 15 % with interleaved scheduling                                 │    │
│  │                                                                                 │    │
│  │  MULTI-NODE SPECIFIC                                                            │    │
│  │  • Measure IB bandwidth independently: `ib_write_bw` or `all_reduce` at 1 GiB   │    │
│  │  • Check NUMA affinity: GPU ↔ NIC should be on same NUMA node                   │    │
│  │  • GPUDirect RDMA: verify `nvidia_peermem` / `nvidia_p2p` kernel modules        │    │
│  │  • If IB BW < 80 % theoretical → check cable, switch firmware, congestion       │    │
│  └─────────────────────────────────────────────────────────────────────────────────┘    │
│                                                                                         │
├─────────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                         │
│  NEW FILES FOR DISTRIBUTED BENCHMARKING                                                 │
│  ═══════════════════════════════════════════════════════════════════════════════════    │
│                                                                                         │
│  reasoning_model/                                                                       │
│  ├── engine/                                                                            │
│  │   └── distributed.py        TensorParallel & PipelineParallel inference engines     │
│  ├── bench/                                                                             │
│  │   ├── dist_comm.py          NCCL all-reduce/all-gather/reduce-scatter/p2p benches   │
│  │   ├── dist_peak.py          NVLink/IB/H2D peak bandwidth + NCCL saturation test    │
│  │   ├── dist_harness.py       torchrun launcher + stdout JSON extraction             │
│  │   ├── dist_inference_bench.py  TP/PP inference scaling benchmark (torchrun module) │
│  │   └── dist_runner.py        (optional) generic distributed benchmark entrypoint    │
│  └── cli/                                                                               │
│      └── bench_dist.py        CLI: comm | peak | inference --nproc N --nnodes M        │
│                                                                                         │
└─────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 5. Integration with Existing Code

### Single-GPU integration
- `perf.benchmark()` stays the **inner loop**. No changes to timing methodology.
- `perf.gpu_peak()` now tries dynamic measurement → hw_config SKU db → hard-coded
  table, in that order.
- `cli.bench.py` and `cli.unified_report.py` continue to work; `bench_suite.py`
  is the new "production" entry point for single-GPU comparisons.
- `bench/report.py` charting is reused for the final Markdown report.
- `bench/hw_config.py` is imported lazily inside functions to avoid circular deps.

### Multi-GPU integration
- `engine/distributed.py` provides `PipelineParallelInferenceEngine` and
  `TensorParallelInferenceEngine` without modifying existing single-GPU engines.
- `bench/dist_harness.py` reuses the same SIGTERM→SIGKILL timeout escalation
  logic as `bench/harness.py`, but applies it to the `torchrun` process group.
- `bench/dist_comm.py` and `bench/dist_peak.py` are self-contained torchrun
  modules; they do not import `perf.py` or `runner.py` to avoid CUDA context
  conflicts inside NCCL process groups.
- `bench/__init__.py` exports both `BenchmarkHarness` (single-GPU) and
  `DistributedHarness` (multi-GPU) for programmatic use.
- All new distributed modules gracefully degrade to single-GPU / CPU when
  `world_size == 1` or CUDA is unavailable.

---

## 6. Success Criteria

### Single-GPU
1. Run `python -m reasoning_model.cli.bench_suite --preset quick` and get a
   Markdown report with speedups for every discovered baseline/optimized pair.
2. An OOM in one variant does not abort the suite.
3. A hung benchmark is killed after 120 s and reported as a failure.
4. MFU/MBU denominators are measured, not looked up in a table.
5. Profiling artifacts are produced when `nsys` / `ncu` are available.
6. `python -c "from reasoning_model.bench.hw_config import detect_gpu; print(detect_gpu().summary())"`
   correctly identifies H100/H200/B200/RTX 4090/RTX 5090 and shows architecture,
   memory type, and theoretical peaks.
7. `runner.py` subprocesses auto-configure PyTorch Inductor/Triton for
   the detected GPU family before model construction.
8. `peak.py` uses architecture-aware tensor sizes (512 MiB for HBM3e,
   128 MiB for GDDR6) so bandwidth measurement reflects real achievable peaks.

### Multi-GPU / Distributed
9. `python -m reasoning_model.cli.bench_dist comm --nproc N` runs NCCL
   all-reduce/all-gather/reduce-scatter/p2p benchmarks and reports bus bandwidth
   vs message size for every GPU count.
10. `python -m reasoning_model.cli.bench_dist peak --nproc N` measures
    NVLink/IB P2P bandwidth, H2D PCIe bandwidth, and NCCL saturation bandwidth.
11. `python -m reasoning_model.cli.bench_dist inference --model-path ...`
    benchmarks tensor-parallel and pipeline-parallel inference scaling and
    reports strong-scaling efficiency.
12. A hung distributed benchmark (e.g. deadlock in NCCL) is killed via
    SIGKILL on the torchrun process group and reported as a failure without
    leaving zombie processes.
