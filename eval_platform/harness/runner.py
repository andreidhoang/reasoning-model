"""
Runner — orchestrates tasks × providers × samples into an ItemRecord stream.

Phase 0 scope:
  * One provider, one or more tasks, N=1 sample by default.
  * Sequential; no cache; no retries; no cross-task batching.
  * Writes `records.jsonl` as items complete (crash-safe for long runs).
  * Computes no aggregates — that's the Analysis layer's job. We DO populate
    pass@1 on the RunSummary for smoke-run convenience.

Non-goals in Phase 0:
  * Retries on provider error (verdict=None; the eval is honest).
  * Content-addressed trace store (we inline prompt+completion in the record).
  * Streaming / progress bars (stderr log lines are enough).
"""

from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path
from typing import Iterable

from reasoning_model.eval_platform.harness.seeds import derive_seed
from reasoning_model.eval_platform.providers.base import Prompt, Provider
from reasoning_model.eval_platform.reports.schema import ItemRecord, RunSummary, validate_item
from reasoning_model.eval_platform.reports.store import RunWriter
from reasoning_model.eval_platform.tasks.base import Task


def run(
    *,
    provider: Provider,
    tasks: list[Task],
    writer: RunWriter,
    summary: RunSummary,
    max_new_tokens: int,
    temperature: float = 0.0,
    top_p: float = 1.0,
    n_samples: int = 1,
    run_seed: int = 0,
    log: callable = print,
) -> RunSummary:
    """Execute `tasks` against `provider`, writing records as we go."""

    n_items = 0
    n_errors = 0
    n_correct = 0
    n_scored = 0

    for task in tasks:
        log(f"[runner] task={task.name} task_sha={task.task_sha[:12]}…")
        for item in task.items():
            # Within a task-item we generate n_samples completions. For greedy
            # (temperature=0) n_samples>1 is wasteful but not incorrect.
            # Use a single batched call per item so each sample gets its own
            # seed by embedding the sample_idx in the derived seed.
            t0 = time.perf_counter()
            per_sample_outputs = []
            for s in range(n_samples):
                seed = derive_seed(run_seed, item.item_id, s)
                grouped = provider.generate(
                    [item.prompt],
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    seed=seed,
                    n=1,
                )
                # grouped is [[one GenerationOutput]]
                per_sample_outputs.append((seed, grouped[0][0]))

            # Verify + emit per-sample records.
            for s, (seed, out) in enumerate(per_sample_outputs):
                verdict = task.verify(item, out)
                # Prompt as the provider actually sent it to the model is the
                # ChatML wrapped form inside the Provider; for Phase 0 we
                # record the user-level prompt (what the task produced).
                prompt_text = item.prompt if isinstance(item.prompt, str) else item.prompt.text

                rec = ItemRecord(
                    run_id=summary.run_id,
                    task=task.name,
                    task_sha=task.task_sha,
                    item_id=item.item_id,
                    sample_idx=s,
                    seed=seed,
                    prompt=prompt_text,
                    prompt_tokens=provider.count_tokens(prompt_text),
                    completion=out.text,
                    completion_tokens=len(out.token_ids),
                    thinking_tokens=None,          # Phase 3 (think_parse integration)
                    finish_reason=out.finish_reason,
                    verdict=verdict.verdict,
                    verdict_detail=verdict.detail,
                    extracted_answer=verdict.extracted,
                    gold_answer=str(item.gold.get("final_answer", "")),
                    gpu_seconds=out.gpu_seconds,
                    wall_seconds=out.wall_seconds,
                    error=out.error,
                    perturbation=None,
                    read_held_out=False,           # canary guard is Phase 1
                )
                validate_item(rec)
                writer.write_item(rec)

                n_items += 1
                if out.error is not None:
                    n_errors += 1
                if verdict.verdict is not None:
                    n_scored += 1
                    if verdict.verdict:
                        n_correct += 1

            dt = time.perf_counter() - t0
            log(f"  item={item.item_id}  verdict={[o[1].finish_reason for o in per_sample_outputs]}  dt={dt:.2f}s")

    # Populate smoke-level aggregate. (Full Analysis happens in Phase 1+.)
    summary.n_items = n_items
    summary.n_errors = n_errors
    summary.aggregate = {
        "pass_at_1": (n_correct / n_scored) if n_scored > 0 else None,
        "n_correct": n_correct,
        "n_scored": n_scored,
        "n_errors": n_errors,
    }
    summary.status = "completed"
    return summary
