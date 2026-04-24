"""
Unified inference-performance report orchestrator.

Sweeps engine-level knobs (dtype × compile_mode × max_cache_len) on top of the
inner (prompt_len × gen_len × batch_size) sweep from `reasoning_model.perf`,
captures GPU power via nvidia-smi, and aggregates every run into a single
Markdown report with PNG charts.

Example:

    # Smoke test (~2 min)
    python3 -m reasoning_model.cli.unified_report \\
        --preset quick --dtypes bfloat16 --compile-modes none,default --cache-lens 4096

    # Full standard sweep
    python3 -m reasoning_model.cli.unified_report --preset standard
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import os
import sys
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch

from reasoning_model.perf import PRESETS, benchmark
from reasoning_model.perf_power import PowerSampler
from reasoning_model.bench.report import EngineConfig, RunRecord, render_markdown


DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "bf16":     torch.bfloat16,
    "float16":  torch.float16,
    "fp16":     torch.float16,
    "float32":  torch.float32,
    "fp32":     torch.float32,
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-path", default="/workspace/.hf_home/gemma-4-e2b-it")
    p.add_argument("--preset", default="standard", choices=list(PRESETS.keys()))
    p.add_argument("--dtypes", default="bfloat16,float16",
                   help="comma-separated: bfloat16,float16,float32")
    p.add_argument("--compile-modes", default="none,default,reduce-overhead",
                   help="comma-separated: none,default,reduce-overhead,max-autotune")
    p.add_argument("--cache-lens", default="4096,8192",
                   help="comma-separated ints")
    p.add_argument("--out-dir", default="/workspace/reasoning_model/bench/unified")
    p.add_argument("--report-md", default="/workspace/reasoning_model/bench/unified_report.md")
    p.add_argument("--charts-dir", default="/workspace/reasoning_model/bench/charts")
    p.add_argument("--power-interval-ms", type=int, default=100)
    p.add_argument("--skip-existing", action="store_true",
                   help="Skip (dtype,compile,cache) cells whose JSON already exists.")
    return p.parse_args()


def _split_csv(s: str) -> list[str]:
    return [x.strip() for x in s.split(",") if x.strip()]


def run_one(model_path: str, dtype_s: str, compile_mode_s: str, cache_len: int,
            preset_name: str, power_interval_ms: int, out_json: str) -> bool:
    """Build engine, run benchmark, save JSON. Return True on success."""
    # Lazy import so a failure in one cell doesn't abort the whole sweep
    from reasoning_model.engine.optimized_inference import OptimizedGemma4InferenceEngine

    dtype = DTYPE_MAP[dtype_s]
    compile_mode = None if compile_mode_s == "none" else compile_mode_s

    print(f"\n{'='*78}\n[cell] dtype={dtype_s} compile={compile_mode_s} cache={cache_len}\n{'='*78}")
    t_load = time.time()
    engine = OptimizedGemma4InferenceEngine.from_pretrained(
        model_path, device="cuda", dtype=dtype,
        compile_mode=compile_mode, max_cache_len=cache_len,
    )
    print(f"[cell] loaded in {time.time()-t_load:.1f}s")

    cfg = PRESETS[preset_name]()
    # Ensure cache can hold (max_prompt + max_gen)
    needed = max(cfg.prompt_lens) + max(cfg.gen_lens)
    if needed > cache_len:
        print(f"[cell] SKIP: preset needs cache {needed} > {cache_len}")
        del engine
        gc.collect()
        torch.cuda.empty_cache()
        return False

    try:
        with PowerSampler(gpu_index=0, interval_ms=power_interval_ms) as ps:
            report = benchmark(engine.model, config=cfg, power_sampler=ps)
    except Exception as e:
        print(f"[cell] FAILED: {e}")
        traceback.print_exc()
        del engine
        gc.collect()
        torch.cuda.empty_cache()
        return False

    # Serialize; attach engine-level metadata for the renderer
    d = dataclasses.asdict(report)
    d["_engine"] = {
        "dtype": dtype_s,
        "compile_mode": compile_mode_s,
        "max_cache_len": cache_len,
    }
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(d, f, indent=2)
    print(f"[cell] wrote {out_json}")

    # Free engine before next cell
    del engine, report
    gc.collect()
    torch.cuda.empty_cache()
    return True


def main() -> int:
    args = parse_args()

    dtypes = _split_csv(args.dtypes)
    compile_modes = _split_csv(args.compile_modes)
    cache_lens = [int(x) for x in _split_csv(args.cache_lens)]

    for d in dtypes:
        if d not in DTYPE_MAP:
            print(f"unknown dtype: {d}", file=sys.stderr)
            return 2

    cells = [(d, cm, cl) for d in dtypes for cm in compile_modes for cl in cache_lens]
    print(f"[orchestrator] {len(cells)} engine cells × inner preset '{args.preset}'")

    os.makedirs(args.out_dir, exist_ok=True)
    json_paths: list[str] = []

    for (d, cm, cl) in cells:
        out_json = os.path.join(args.out_dir, f"{d}_{cm}_c{cl}.json")
        if args.skip_existing and os.path.exists(out_json):
            print(f"[orchestrator] skip-existing: {out_json}")
            json_paths.append(out_json)
            continue
        ok = run_one(args.model_path, d, cm, cl, args.preset,
                     args.power_interval_ms, out_json)
        if ok:
            json_paths.append(out_json)

    if not json_paths:
        print("[orchestrator] no successful cells — nothing to render")
        return 1

    # Render unified report
    from reasoning_model.bench.report import load_runs
    runs = load_runs(json_paths)
    out_md = render_markdown(runs, args.report_md, args.charts_dir)
    print(f"\n[orchestrator] unified report written → {out_md}")
    print(f"[orchestrator] charts in → {args.charts_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
