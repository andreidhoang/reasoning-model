"""
Scaffolds as Provider decorators.

A scaffold wraps a base Provider and exposes the same interface, so the harness
never distinguishes `qwen3_5@greedy` from `qwen3_5@sc32` — they are different
Provider objects with different `name` + `scaffold_sha`. This is how we make
"scaffold is part of the SUT" unforgeable.

Phase 0: only `greedy()` is implemented. `self_consistency` and
`with_think_budget` land in Phase 3.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

from reasoning_model.eval_platform.providers.base import GenerationOutput, Prompt, Provider


def _sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


@dataclass
class _GreedyProvider:
    """Forces temperature=0, n=1. The most boring (and most reproducible) scaffold."""
    base: Provider
    name: str
    model_sha: str
    tokenizer_sha: str
    scaffold_sha: str
    max_context: int

    def generate(
        self,
        prompts: list[Prompt],
        *,
        max_new_tokens: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        stop: list[str] | None = None,
        seed: int | None = None,
        n: int = 1,
        return_logprobs: bool = False,
    ) -> list[list[GenerationOutput]]:
        # Enforce the scaffold's invariants regardless of what the caller asked for.
        return self.base.generate(
            prompts,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            top_p=1.0,
            stop=stop,
            seed=seed,
            n=1,
            return_logprobs=return_logprobs,
        )

    def score_choices(self, prompt: str, choices: list[str]) -> list[float]:
        return self.base.score_choices(prompt, choices)

    def count_tokens(self, text: str) -> int:
        return self.base.count_tokens(text)


def greedy(base: Provider) -> Provider:
    """Return a new Provider that always generates greedily (temperature=0, n=1)."""
    scaffold_cfg = {"kind": "greedy", "temperature": 0.0, "n": 1}
    scaffold_sha = _sha(scaffold_cfg)
    base_short = base.name.split("@", 1)[0] if "@" in base.name else base.name
    return _GreedyProvider(
        base=base,
        name=f"{base_short}@greedy",
        model_sha=base.model_sha,
        tokenizer_sha=base.tokenizer_sha,
        scaffold_sha=scaffold_sha,
        max_context=base.max_context,
    )
