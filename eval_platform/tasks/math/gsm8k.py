"""
GSM8K task — Phase 0 anchor.

Dataset: vendored 50-item subset at `data/datasets/gsm8k_subset.jsonl`
(first 50 of the canonical GSM8K test set; source hash recorded in sibling
`.meta.json`).

Prompt template: single-turn chat, instruction asks the model to put the final
answer in `\\boxed{…}`. We DO NOT few-shot — few-shot prompting is a scaffold
choice, not a task property, and mixing them makes comparisons incoherent.

Verifier: extract with `boxed.extract_answer`, then `sympy_eq.equivalent`
against the gold numeric string. Normalization handles integer-vs-decimal,
commas as thousands separators, unicode minus, and LaTeX fractions.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from reasoning_model.eval_platform.providers.base import GenerationOutput, Prompt
from reasoning_model.eval_platform.tasks.base import TaskItem, Verdict, task_sha_of
from reasoning_model.eval_platform.verifiers.boxed import extract_answer
from reasoning_model.eval_platform.verifiers.sympy_eq import equivalent


# Path resolves from repo root: /workspace/eval_platform/data/…
_DATA_PATH = Path(__file__).resolve().parents[3] / "data" / "datasets" / "gsm8k_subset.jsonl"


PROMPT_TEMPLATE = (
    "Solve the following grade-school math problem. "
    "Think step by step, then put your final numeric answer inside \\boxed{{...}}.\n\n"
    "Problem: {question}"
)
VERIFIER_ID = "boxed+sympy_eq@v1"


@dataclass
class GSM8KTask:
    name: str = "gsm8k"
    split: str = "test"                # the vendored subset is first-50 of the test split
    kind: str = "generate"
    max_items: int | None = None       # if set, truncate after loading (handy for --quick)

    def __post_init__(self):
        if not _DATA_PATH.exists():
            raise FileNotFoundError(
                f"GSM8K subset not found at {_DATA_PATH}. "
                f"Re-run the vendoring script (see data/datasets/gsm8k_subset.meta.json)."
            )
        with open(_DATA_PATH, "rb") as f:
            raw = f.read()
        self._dataset_sha = hashlib.sha256(raw).hexdigest()
        self._rows = [json.loads(l) for l in raw.decode().splitlines() if l.strip()]
        if self.max_items is not None:
            self._rows = self._rows[: self.max_items]
        self.task_sha = task_sha_of(
            dataset_sha=self._dataset_sha,
            prompt_template=PROMPT_TEMPLATE,
            verifier_id=VERIFIER_ID,
        )

    def items(self) -> Iterable[TaskItem]:
        for row in self._rows:
            prompt: Prompt = PROMPT_TEMPLATE.format(question=row["question"])
            yield TaskItem(
                item_id=row["item_id"],
                prompt=prompt,
                gold={"final_answer": row["final_answer"]},
                meta={"dataset": "gsm8k", "split": self.split},
            )

    def verify(self, item: TaskItem, output: GenerationOutput) -> Verdict:
        if output.error is not None:
            return Verdict(verdict=None, extracted=None,
                           detail={"reason": "provider_error", "error": output.error})
        if not output.text.strip():
            return Verdict(verdict=None, extracted=None,
                           detail={"reason": "empty_completion"})

        extracted = extract_answer(output.text)
        gold = item.gold["final_answer"]

        ok = equivalent(extracted.normalized or extracted.raw, gold)
        return Verdict(
            verdict=bool(ok),
            extracted=extracted.raw,
            detail={
                "extraction_source": extracted.source,
                "normalized": extracted.normalized,
                "gold": gold,
            },
        )
