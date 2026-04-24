"""
Run-directory layout and JSONL writer.

One run directory per invocation, content-addressed by (model_sha, provider_name,
suite, timestamp, short run_id). Writing `records.jsonl` line-by-line means a
crashed run still leaves partial results on disk — good for long suites.

The layout mirrors what the plan spec describes; changing it requires a version
bump in `reports/schema.py` (readers must keep working against old run dirs).
"""

from __future__ import annotations

import datetime as _dt
import json
from dataclasses import asdict
from pathlib import Path

from reasoning_model.eval_platform.reports.schema import ItemRecord, RunSummary, validate_summary


def run_dir_for(
    *,
    root: Path,
    model_sha: str,
    provider_name: str,
    suite: str,
    run_id: str,
    started_at: str | None = None,
) -> Path:
    """`runs/<model_sha[:12]>/<provider_name>/<suite>/<ts>-<run_id_short>/`."""
    ts = (started_at or _dt.datetime.utcnow().isoformat() + "Z").replace(":", "").split(".")[0]
    short_run = run_id[:8]
    p = root / model_sha[:12] / provider_name / suite / f"{ts}-{short_run}"
    p.mkdir(parents=True, exist_ok=True)
    return p


class RunWriter:
    """Buffered JSONL + summary writer."""

    def __init__(self, run_path: Path):
        self.run_path = run_path
        self._records_f = open(run_path / "records.jsonl", "w", buffering=1)  # line-buffered
        self._closed = False

    def write_item(self, rec: ItemRecord) -> None:
        self._records_f.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")

    def write_summary(self, summary: RunSummary) -> None:
        validate_summary(summary)
        with open(self.run_path / "summary.json", "w") as f:
            json.dump(asdict(summary), f, indent=2, ensure_ascii=False)

    def close(self) -> None:
        if not self._closed:
            self._records_f.close()
            self._closed = True

    def __enter__(self): return self
    def __exit__(self, *a): self.close()


def load_records(run_path: Path) -> list[dict]:
    """Re-read records.jsonl as dicts (raw — use schema.ItemRecord(**d) to typecheck)."""
    records: list[dict] = []
    with open(run_path / "records.jsonl") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def load_summary(run_path: Path) -> dict:
    with open(run_path / "summary.json") as f:
        return json.load(f)
