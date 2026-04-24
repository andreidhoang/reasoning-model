"""
Task protocol.

A Task is: a dataset, a prompt template, and a verifier. Its `task_sha` is the
hash of all three — change any one and you have a different task (and the
records stop comparing across runs, which is the correct behavior).

Tasks are pure:
  * `items()` yields input data.
  * `render(item)` produces a Prompt (str or MultimodalPrompt).
  * `verify(item, output)` produces a Verdict.

They do NOT know about samples, seeds, pass^k, or runs. Those live in the
Runner and Analysis layers, so we can recompute k post-hoc without re-running.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Iterable, Protocol, runtime_checkable

from reasoning_model.eval_platform.providers.base import GenerationOutput, Prompt


@dataclass
class TaskItem:
    item_id: str                       # stable across runs
    prompt: Prompt                     # rendered, ready for the provider
    gold: dict[str, Any]               # reference data (answer, choices, tests, …)
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class Verdict:
    verdict: bool | None               # None = verifier couldn't decide (never an "error")
    extracted: str | None
    detail: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class Task(Protocol):
    name: str
    task_sha: str
    split: str                         # "dev" | "test" | "held_out"
    kind: str                          # "generate" | "mcq_logprob"

    def items(self) -> Iterable[TaskItem]:
        ...

    def verify(self, item: TaskItem, output: GenerationOutput) -> Verdict:
        ...


# ---------------------------------------------------------------------------
# Hashing helper — used by concrete tasks to compute their task_sha
# ---------------------------------------------------------------------------

def task_sha_of(*, dataset_sha: str, prompt_template: str, verifier_id: str) -> str:
    """Combine dataset + template + verifier id into a task identity hash."""
    blob = json.dumps(
        {"dataset_sha": dataset_sha, "prompt_template": prompt_template, "verifier_id": verifier_id},
        sort_keys=True,
    ).encode()
    return hashlib.sha256(blob).hexdigest()
