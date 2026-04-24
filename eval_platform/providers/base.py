"""
Provider protocol — the SUT abstraction.

A Provider is `model + tokenizer + scaffold + decoding config`. Wrapping the
reasoning_model engines lets the eval harness treat Qwen3.5, Gemma4, any HF
baseline, and scaffolded variants (self-consistency, react-tools, ...)
uniformly, while keeping the full provenance hash trail in every run record.

Design calls enforced here:
  * `generate()` and `score_choices()` are distinct — MCQ logprob scoring uses
    teacher-forced forward passes, not free-form generation with regex.
  * Multimodal Prompt type is defined in Phase 0 even though impl lands in
    Phase 5; this avoids a schema break later.
  * No streaming — streaming is a CLI concern and blocks batching.
  * Provider errors bubble up as `error=...` on GenerationOutput;
    the harness (not the Provider) decides whether that becomes verdict=None.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, Union, runtime_checkable


# ---------------------------------------------------------------------------
# Prompt types
# ---------------------------------------------------------------------------

@dataclass
class MultimodalPrompt:
    """Multimodal input — implementation lands in Phase 5 for Gemma4.

    Raw bytes rather than paths so the Provider owns decoding (centralised
    preprocessing + easier to hash).
    """
    text: str
    images: list[bytes] | None = None
    audio: list[bytes] | None = None


Prompt = Union[str, MultimodalPrompt]


# ---------------------------------------------------------------------------
# Generation output
# ---------------------------------------------------------------------------

@dataclass
class GenerationOutput:
    text: str
    token_ids: list[int] = field(default_factory=list)
    logprobs: list[float] | None = None        # per-generated-token, if requested
    finish_reason: str = "stop"                 # "stop" | "length" | "error"
    stop_reason: str | None = None              # which stop string matched
    gpu_seconds: float = 0.0
    wall_seconds: float = 0.0
    error: str | None = None


# ---------------------------------------------------------------------------
# Provider protocol
# ---------------------------------------------------------------------------

@runtime_checkable
class Provider(Protocol):
    """The SUT interface. Every eval hits this; nothing else touches the model."""

    name: str                 # e.g. "qwen3_5@greedy"
    model_sha: str            # sha256 of weights (sorted safetensors shard hashes)
    tokenizer_sha: str        # sha256 of tokenizer.json
    scaffold_sha: str         # sha256 of scaffold config
    max_context: int          # informational; harness respects this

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
        """Generate completions. Outer list = prompts, inner list = n samples.

        Contract:
          * Deterministic given (prompts, seed) at temperature=0.
          * Errors surface as `error=...` with `finish_reason="error"`; the
            Provider must never raise mid-batch.
          * Implementation may chunk internally to fit kernel constraints.
        """
        ...

    def score_choices(
        self,
        prompt: str,
        choices: list[str],
    ) -> list[float]:
        """Sum-logprob of each choice continuation under `prompt`.

        Used by MCQ tasks (MMLU-Pro, GPQA) — avoids regex-on-free-form noise.
        Implementation tokenizes `prompt + choice` jointly and scores only the
        choice tokens under the prompt prefix.
        """
        ...

    def count_tokens(self, text: str) -> int:
        ...
