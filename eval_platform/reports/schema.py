"""
Record schema — the eval platform's data contract.

Every number this platform reports is derived from a stream of `ItemRecord`s
and exactly one `RunSummary`. If you add a field, you have changed the contract;
update `test_schema_golden.py` or the test will (correctly) fail.

No pydantic. Stdlib dataclasses are enough and avoid a heavy dep.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


# ---------------------------------------------------------------------------
# Per-sample record (one JSONL line per task-item × sample)
# ---------------------------------------------------------------------------

@dataclass
class ItemRecord:
    # Identity / joins
    run_id: str
    task: str
    task_sha: str
    item_id: str
    sample_idx: int
    seed: int

    # Prompt + completion (full trace is in traces/<sha>.json.zst in Phase 2+;
    # for Phase 0 we inline everything for debugging)
    prompt: str
    prompt_tokens: int
    completion: str
    completion_tokens: int
    thinking_tokens: int | None

    # Outcome
    finish_reason: str                 # "stop" | "length" | "error"
    verdict: bool | None               # None = verifier couldn't decide (not an error)
    verdict_detail: dict[str, Any]
    extracted_answer: str | None
    gold_answer: str

    # Cost
    gpu_seconds: float
    wall_seconds: float

    # Flags
    error: str | None = None
    perturbation: str | None = None
    read_held_out: bool = False

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Run summary (one JSON sidecar per run directory)
# ---------------------------------------------------------------------------

@dataclass
class RunSummary:
    # Identity
    run_id: str
    started_at: str                    # ISO-8601 UTC
    completed_at: str | None
    status: str                        # "running" | "completed" | "failed"

    # Code provenance
    git_sha_eval: str
    git_sha_reasoning_model: str

    # SUT (system under test) provenance — every field below is load-bearing.
    # Dropping any of them silently makes scores incomparable.
    provider_name: str
    provider_config: dict[str, Any]
    model_sha: str                     # sha256 of weights
    tokenizer_sha: str                 # sha256 of tokenizer.json
    scaffold_sha: str

    # Suite + tasks
    suite: str
    task_names: list[str]
    task_shas: dict[str, str]

    # Run knobs
    n_samples: int                     # how many samples per item
    run_seed: int

    # Environment
    hardware: dict[str, Any]           # gpu, driver, torch_version, cuda_version, dtype

    # Canary / contamination state
    read_held_out: bool
    final_report: bool
    canary_hits: list[str]

    # Aggregate counters (filled on completion by analysis layer; raw input to stats)
    n_items: int = 0
    n_errors: int = 0
    aggregate: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

_ALLOWED_FINISH = {"stop", "length", "error"}
_ALLOWED_STATUS = {"running", "completed", "failed"}


def validate_item(rec: ItemRecord) -> None:
    """Cheap structural check — catches schema drift at write time, not in analysis."""
    if rec.finish_reason not in _ALLOWED_FINISH:
        raise ValueError(f"finish_reason {rec.finish_reason!r} not in {_ALLOWED_FINISH}")
    if rec.verdict is not None and not isinstance(rec.verdict, bool):
        raise TypeError(f"verdict must be bool or None, got {type(rec.verdict)}")
    if rec.sample_idx < 0:
        raise ValueError(f"sample_idx {rec.sample_idx} < 0")
    if rec.prompt_tokens < 0 or rec.completion_tokens < 0:
        raise ValueError("token counts must be non-negative")


def validate_summary(s: RunSummary) -> None:
    if s.status not in _ALLOWED_STATUS:
        raise ValueError(f"status {s.status!r} not in {_ALLOWED_STATUS}")
    required_sha = ["model_sha", "tokenizer_sha", "scaffold_sha", "git_sha_eval"]
    for k in required_sha:
        v = getattr(s, k)
        if not isinstance(v, str) or not v:
            raise ValueError(f"{k} must be a non-empty string, got {v!r}")
