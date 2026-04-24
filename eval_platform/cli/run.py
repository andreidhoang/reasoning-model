"""
`eval-run` CLI — single entry point for Phase 0.

Usage:
    python -m eval_platform.cli.run \
        --suite configs/suites/smoke.yaml \
        --provider configs/providers/qwen3_5_0_8b.yaml \
        [--run-seed 0] [--max-items 50] [--output-root runs/]

Produces a run directory with records.jsonl, summary.json, report.md.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import platform
import subprocess
import sys
import uuid
from pathlib import Path

import yaml

# Make reasoning_model importable (we're not installed by pip either, right now).
_REPO_ROOT = Path("/workspace")
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch   # noqa: E402

from reasoning_model.eval_platform.harness.runner import run as run_harness   # noqa: E402
from reasoning_model.eval_platform.providers.decorators import greedy          # noqa: E402
from reasoning_model.eval_platform.providers.gemma4 import Gemma4Provider     # noqa: E402
from reasoning_model.eval_platform.providers.qwen3_5 import Qwen35Provider    # noqa: E402
from reasoning_model.eval_platform.reports.markdown import render as render_md  # noqa: E402
from reasoning_model.eval_platform.reports.schema import RunSummary            # noqa: E402
from reasoning_model.eval_platform.reports.store import RunWriter, run_dir_for  # noqa: E402
from reasoning_model.eval_platform.tasks.math.gsm8k import GSM8KTask            # noqa: E402


_DTYPE_MAP = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}

# Registry of task names → constructor. Phase 0 has exactly one.
_TASKS = {
    "gsm8k": GSM8KTask,
}

# Registry of provider kinds → constructor.
_PROVIDERS = {
    "qwen3_5_local": Qwen35Provider.from_checkpoint,
    "gemma4_local":  Gemma4Provider.from_checkpoint,
}


def _git_sha(path: Path) -> str:
    """Best-effort git sha of `path`. Returns 'unknown' if not in a repo."""
    try:
        out = subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL, timeout=2,
        )
        return out.decode().strip()
    except Exception:
        return "unknown"


def _hardware_info(dtype_str: str) -> dict:
    info = {
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "dtype": dtype_str,
    }
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        info["cuda_version"] = torch.version.cuda
    return info


def _build_provider(provider_cfg: dict):
    kind = provider_cfg["kind"]
    if kind not in _PROVIDERS:
        raise ValueError(f"unknown provider kind {kind!r}; have {list(_PROVIDERS)}")
    ctor = _PROVIDERS[kind]
    dtype = _DTYPE_MAP[provider_cfg.get("dtype", "bf16")]
    base = ctor(
        provider_cfg["checkpoint"],
        device=provider_cfg.get("device", "cuda"),
        dtype=dtype,
        compile_mode=provider_cfg.get("compile_mode"),
        system_prompt=provider_cfg.get("system_prompt", "You are a helpful assistant."),
        max_context=provider_cfg.get("max_context", 4096),
        max_batch=provider_cfg.get("max_batch", 4),
    )

    scaffold = provider_cfg.get("scaffold", "none")
    if scaffold == "none":
        base.name = f"{base.name}@plain"
        return base
    if scaffold == "greedy":
        return greedy(base)
    raise ValueError(f"unknown scaffold {scaffold!r} (Phase 0: none|greedy)")


def _build_tasks(suite_cfg: dict):
    tasks = []
    for t in suite_cfg["tasks"]:
        ctor = _TASKS[t["name"]]
        kwargs = {k: v for k, v in t.items() if k in {"max_items", "split"}}
        tasks.append(ctor(**kwargs))
    return tasks


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="eval-run")
    p.add_argument("--suite", required=True, help="Path to suite YAML")
    p.add_argument("--provider", required=True, help="Path to provider YAML")
    p.add_argument("--run-seed", type=int, default=None, help="Overrides suite.harness.run_seed")
    p.add_argument("--max-items", type=int, default=None, help="Truncate each task (debug)")
    p.add_argument("--output-root", default="/workspace/eval_platform/runs", help="Run-dir root")
    p.add_argument("--final-report", action="store_true",
                   help="Permit reading held-out canary splits (Phase 1+); noop in Phase 0")
    args = p.parse_args(argv)

    suite_cfg = yaml.safe_load(open(args.suite))
    provider_cfg = yaml.safe_load(open(args.provider))

    if args.max_items is not None:
        for t in suite_cfg["tasks"]:
            t["max_items"] = args.max_items

    provider = _build_provider(provider_cfg)
    tasks = _build_tasks(suite_cfg)

    dtype_str = provider_cfg.get("dtype", "bf16")
    run_id = str(uuid.uuid4())
    started_at = _dt.datetime.utcnow().isoformat() + "Z"

    run_path = run_dir_for(
        root=Path(args.output_root),
        model_sha=provider.model_sha,
        provider_name=provider.name.replace("@", "-at-").replace("/", "_"),
        suite=suite_cfg["name"],
        run_id=run_id,
        started_at=started_at.replace(":", "").split(".")[0],
    )
    print(f"[eval] run_path={run_path}", file=sys.stderr)

    summary = RunSummary(
        run_id=run_id,
        started_at=started_at,
        completed_at=None,
        status="running",
        git_sha_eval=_git_sha(Path("/workspace/eval_platform")),
        git_sha_reasoning_model=_git_sha(Path("/workspace/reasoning_model")),
        provider_name=provider.name,
        provider_config=provider_cfg,
        model_sha=provider.model_sha,
        tokenizer_sha=provider.tokenizer_sha,
        scaffold_sha=provider.scaffold_sha,
        suite=suite_cfg["name"],
        task_names=[t.name for t in tasks],
        task_shas={t.name: t.task_sha for t in tasks},
        n_samples=suite_cfg["harness"].get("n_samples", 1),
        run_seed=args.run_seed if args.run_seed is not None else suite_cfg["harness"].get("run_seed", 0),
        hardware=_hardware_info(dtype_str),
        read_held_out=False,
        final_report=args.final_report,
        canary_hits=[],
    )

    with RunWriter(run_path) as writer:
        try:
            summary = run_harness(
                provider=provider,
                tasks=tasks,
                writer=writer,
                summary=summary,
                max_new_tokens=suite_cfg["decoding"]["max_new_tokens"],
                temperature=suite_cfg["decoding"].get("temperature", 0.0),
                top_p=suite_cfg["decoding"].get("top_p", 1.0),
                n_samples=summary.n_samples,
                run_seed=summary.run_seed,
                log=lambda m: print(m, file=sys.stderr),
            )
            summary.completed_at = _dt.datetime.utcnow().isoformat() + "Z"
        except Exception as e:
            summary.status = "failed"
            summary.completed_at = _dt.datetime.utcnow().isoformat() + "Z"
            summary.aggregate = {"error": repr(e)}
            writer.write_summary(summary)
            raise
        writer.write_summary(summary)

    md = render_md(run_path)
    print(f"[eval] report={md}", file=sys.stderr)

    agg = summary.aggregate
    print(json.dumps({
        "run_id": run_id,
        "run_path": str(run_path),
        "pass_at_1": agg.get("pass_at_1"),
        "n_correct": agg.get("n_correct"),
        "n_scored": agg.get("n_scored"),
        "n_errors": agg.get("n_errors"),
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
