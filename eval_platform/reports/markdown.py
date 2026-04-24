"""
Minimal markdown report — stdlib only, no matplotlib in Phase 0.

Goal: a developer scanning `report.md` should get (a) what ran, (b) headline
numbers, (c) the first handful of wrong/errored items with trace excerpts,
so they can *see the failures* without opening records.jsonl in a viewer.
"""

from __future__ import annotations

import json
from pathlib import Path


def render(run_path: Path, *, n_failure_samples: int = 5) -> Path:
    summary = json.load(open(run_path / "summary.json"))
    records = [json.loads(l) for l in open(run_path / "records.jsonl") if l.strip()]

    lines: list[str] = []
    lines.append(f"# Eval run `{summary['run_id'][:8]}`")
    lines.append("")
    lines.append(f"- suite: **{summary['suite']}**")
    lines.append(f"- provider: **{summary['provider_name']}**")
    lines.append(f"- model_sha: `{summary['model_sha'][:12]}…`")
    lines.append(f"- tokenizer_sha: `{summary['tokenizer_sha'][:12]}…`")
    lines.append(f"- scaffold_sha: `{summary['scaffold_sha'][:12]}…`")
    lines.append(f"- started: {summary['started_at']}")
    lines.append(f"- completed: {summary.get('completed_at')}")
    lines.append(f"- status: **{summary['status']}**")
    lines.append(f"- hardware: `{json.dumps(summary['hardware'])}`")
    lines.append("")

    agg = summary.get("aggregate", {})
    pass_at_1 = agg.get("pass_at_1")
    lines.append("## Headline")
    if pass_at_1 is None:
        lines.append("No scored items (everything errored or verifier abstained).")
    else:
        lines.append(f"- **pass@1 = {pass_at_1 * 100:.1f}%**  ({agg['n_correct']}/{agg['n_scored']})")
        lines.append(f"- n_errors: {agg['n_errors']}")
        lines.append(f"- n_items (records): {summary['n_items']}")
    lines.append("")

    # Per-task breakdown (Phase 0: simple per-task pass rate).
    by_task: dict[str, list[dict]] = {}
    for r in records:
        by_task.setdefault(r["task"], []).append(r)
    lines.append("## Per-task")
    lines.append("")
    lines.append("| task | n | n_correct | n_scored | pass@1 | n_errors |")
    lines.append("|---|---|---|---|---|---|")
    for task, rows in by_task.items():
        nc = sum(1 for r in rows if r["verdict"] is True)
        ns = sum(1 for r in rows if r["verdict"] is not None)
        ne = sum(1 for r in rows if r["error"] is not None)
        p = f"{(nc/ns)*100:.1f}%" if ns else "n/a"
        lines.append(f"| {task} | {len(rows)} | {nc} | {ns} | {p} | {ne} |")
    lines.append("")

    # Failure & error samples.
    failures = [r for r in records if r["verdict"] is False][:n_failure_samples]
    errors = [r for r in records if r["error"] is not None][:n_failure_samples]
    if failures:
        lines.append("## First failures")
        for r in failures:
            lines.append(f"### {r['task']} / {r['item_id']}")
            lines.append(f"- gold: `{r['gold_answer']}`")
            lines.append(f"- extracted: `{r['extracted_answer']}`")
            lines.append(f"- extraction_source: `{r['verdict_detail'].get('extraction_source')}`")
            lines.append("")
            lines.append("```text")
            lines.append(r["completion"].strip()[:2000])
            lines.append("```")
            lines.append("")
    if errors:
        lines.append("## Errors")
        for r in errors:
            lines.append(f"- {r['task']}/{r['item_id']}: `{r['error']}`")
        lines.append("")

    out = run_path / "report.md"
    out.write_text("\n".join(lines))
    return out
