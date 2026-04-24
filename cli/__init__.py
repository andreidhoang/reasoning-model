"""
Command-line entry points for reasoning_model.

Benchmarking
------------
``cli.bench_suite``
    Single-GPU production sweep. Discovers ``@register_benchmark`` baseline /
    optimized pairs from ``bench/registry/``, runs each in an isolated
    subprocess with timeout + profiling, writes JSON + Markdown report.
    THIS IS THE MAIN ENTRY POINT for single-GPU benchmarking.

    Examples::

        python -m reasoning_model.cli.bench_suite --list
        python -m reasoning_model.cli.bench_suite --preset standard
        python -m reasoning_model.cli.bench_suite --filter 'gemma4-*'

``cli.bench_dist``
    Multi-GPU sweep via torchrun. Subcommands: ``comm`` (NCCL micro-benches),
    ``peak`` (NVLink/IB/H2D bandwidth), ``inference`` (TP/PP scaling).

``cli.bench_vllm``
    One-off head-to-head vs vLLM on the same checkpoint. Stays separate
    because vLLM owns its own process model.

``cli.unified_report``
    Knob-grid sweep: ``dtype x compile_mode x max_cache_len`` cells with
    ``PowerSampler``. Use when you want power data and a knob matrix rather
    than baseline/optimized comparisons.

``cli.bench``
    One-off single-model run with optional ``--checkpoint``. Different
    audience from ``bench_suite``: no comparison, no isolation, just runs
    ``perf.benchmark`` on one model.

``cli.compare``
    Diff two raw ``perf.benchmark`` JSONs cell-by-cell.

Inference / chat
----------------
``cli.infer``        - one-shot generation (dummy or real checkpoint).
``cli.chat``         - interactive REPL.
``cli.infer_gemma4`` / ``cli.chat_gemma4`` - Gemma4-specific variants.

Diagnostics
-----------
``cli.gpu_status``   - print GPU utilization / memory / power.

Profiling
---------
There is no dedicated profiling CLI. ``nsys`` and ``ncu`` are auto-wrapped by
the harness when on ``$PATH``; ``--fast`` disables them. PyTorch Profiler runs
inside each subprocess. Outputs land in ``bench/profiles/``.
"""
