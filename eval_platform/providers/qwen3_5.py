"""
Qwen3.5 Provider — wraps `reasoning_model.engine.Qwen3_5InferenceEngine`.

What this adapter owns (beyond what the engine gives us):
  * Deterministic seeding (engine has no `seed` parameter — we set torch.manual_seed
    before each generate call so the RNG-consuming sampling ops are reproducible).
  * Stop-string handling (the engine's EOS logic only fires at batch=1; we apply
    stop-string truncation post-decode for batched rollouts).
  * ChatML wrapping (the task passes a raw user prompt; we add the system message
    and the `<|im_start|>assistant\\n` generation prompt).
  * Wall / GPU time accounting per prompt (cudaEvent when available, else wall).
  * `model_sha` / `tokenizer_sha` / `scaffold_sha` provenance.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch
import torch.nn.functional as F

from reasoning_model.eval_platform.providers.base import GenerationOutput, Prompt

# Make the reasoning_model package importable without a pyproject install.
import sys as _sys
if "/workspace" not in _sys.path:
    _sys.path.insert(0, "/workspace")

from reasoning_model.engine import Qwen3_5InferenceEngine  # type: ignore
from reasoning_model.engine.chatml import format_chatml  # type: ignore


# ---------------------------------------------------------------------------
# Hashing helpers
# ---------------------------------------------------------------------------

def _hash_file(path: Path, _buf: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(_buf), b""):
            h.update(chunk)
    return h.hexdigest()


def _hash_weights(model_dir: Path) -> str:
    """SHA256 over sorted safetensors shard file hashes. Stable across machines."""
    shards = sorted(model_dir.glob("*.safetensors*"))
    shards = [s for s in shards if not s.name.endswith(".index.json")]
    if not shards:
        raise FileNotFoundError(f"no safetensors shards in {model_dir}")
    per = [f"{s.name}:{_hash_file(s)}" for s in shards]
    return hashlib.sha256("|".join(per).encode()).hexdigest()


# ---------------------------------------------------------------------------
# Provider implementation
# ---------------------------------------------------------------------------

DEFAULT_SYSTEM = "You are a helpful assistant."


class Qwen35Provider:
    """Concrete Provider for Qwen3.5, backed by `Qwen3_5InferenceEngine`."""

    def __init__(
        self,
        engine: Qwen3_5InferenceEngine,
        *,
        model_sha: str,
        tokenizer_sha: str,
        provider_name: str = "qwen3_5",
        system_prompt: str = DEFAULT_SYSTEM,
        max_context: int = 4096,
        max_batch: int = 4,
    ):
        self._engine = engine
        self._tok = engine.tokenizer
        self._system_prompt = system_prompt
        self._max_batch = max_batch

        # Required Provider-protocol attributes
        self.name = provider_name
        self.model_sha = model_sha
        self.tokenizer_sha = tokenizer_sha
        self.max_context = max_context

        # A bare, unscaffolded provider has a null scaffold hash. Decorators override this.
        scaffold_cfg = {"kind": "plain", "system_prompt": system_prompt}
        self.scaffold_sha = hashlib.sha256(
            json.dumps(scaffold_cfg, sort_keys=True).encode()
        ).hexdigest()

    # -----------------------------------------------------------------------
    # Construction
    # -----------------------------------------------------------------------

    @classmethod
    def from_checkpoint(
        cls,
        model_dir: str | Path,
        *,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        compile_mode: str | None = None,
        system_prompt: str = DEFAULT_SYSTEM,
        max_context: int = 4096,
        max_batch: int = 4,
    ) -> "Qwen35Provider":
        model_dir = Path(model_dir)
        model_sha = _hash_weights(model_dir)
        tok_path = model_dir / "tokenizer.json"
        tokenizer_sha = _hash_file(tok_path)

        engine = Qwen3_5InferenceEngine.from_pretrained(
            str(model_dir),
            device=device,
            dtype=dtype,
            compile_mode=compile_mode,
            load_tokenizer=True,
        )
        return cls(
            engine,
            model_sha=model_sha,
            tokenizer_sha=tokenizer_sha,
            system_prompt=system_prompt,
            max_context=max_context,
            max_batch=max_batch,
        )

    # -----------------------------------------------------------------------
    # Tokenization helpers
    # -----------------------------------------------------------------------

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        return len(self._tok.encode(text).ids)

    def _render_chatml(self, user_text: str) -> str:
        return format_chatml(
            [{"role": "system", "content": self._system_prompt},
             {"role": "user", "content": user_text}],
            add_generation_prompt=True,
        )

    def _decode(self, ids: list[int]) -> str:
        return self._tok.decode(ids)

    # -----------------------------------------------------------------------
    # Generate
    # -----------------------------------------------------------------------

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
        # Phase 0: text-only.
        text_prompts: list[str] = []
        for p in prompts:
            if isinstance(p, str):
                text_prompts.append(p)
            else:
                raise NotImplementedError("multimodal prompts land in Phase 5")

        chatml = [self._render_chatml(t) for t in text_prompts]
        do_sample = temperature > 0.0
        # n samples per prompt → flatten, then unflatten after.
        flat: list[str] = []
        flat_map: list[int] = []             # flat[i] -> prompt index
        for i, c in enumerate(chatml):
            for _ in range(max(1, n)):
                flat.append(c)
                flat_map.append(i)

        # Process in micro-batches to respect GPU memory.
        outputs_flat: list[GenerationOutput] = []
        for start in range(0, len(flat), self._max_batch):
            batch = flat[start : start + self._max_batch]
            outputs_flat.extend(
                self._generate_one_batch(
                    batch,
                    max_new_tokens=max_new_tokens,
                    do_sample=do_sample,
                    temperature=max(temperature, 1e-5),   # engine guards against /0 but be safe
                    top_p=top_p,
                    stop=stop,
                    seed=seed,
                    return_logprobs=return_logprobs,
                )
            )

        # Unflatten: group by original prompt idx preserving order.
        grouped: list[list[GenerationOutput]] = [[] for _ in prompts]
        for out, pi in zip(outputs_flat, flat_map):
            grouped[pi].append(out)
        return grouped

    def _generate_one_batch(
        self,
        prompts_chatml: list[str],
        *,
        max_new_tokens: int,
        do_sample: bool,
        temperature: float,
        top_p: float,
        stop: list[str] | None,
        seed: int | None,
        return_logprobs: bool,
    ) -> list[GenerationOutput]:
        if seed is not None:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

        # Pre-tokenize so we can compute prompt_len per row (for slicing completions).
        prompt_ids_per_row = [self._tok.encode(p).ids for p in prompts_chatml]
        prompt_lens = [len(ids) for ids in prompt_ids_per_row]

        wall_start = time.perf_counter()
        use_cuda_event = torch.cuda.is_available() and self._engine.device.type == "cuda"
        if use_cuda_event:
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()

        try:
            result = self._engine.generate(
                prompts_chatml,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                temperature=temperature,
                top_p=top_p,
                return_logprobs=return_logprobs,
            )
        except Exception as e:
            wall = time.perf_counter() - wall_start
            return [
                GenerationOutput(text="", token_ids=[], logprobs=None,
                                 finish_reason="error", stop_reason=None,
                                 gpu_seconds=0.0, wall_seconds=wall, error=str(e))
                for _ in prompts_chatml
            ]

        if use_cuda_event:
            ev1.record()
            torch.cuda.synchronize()
            gpu_ms = ev0.elapsed_time(ev1)
        else:
            gpu_ms = (time.perf_counter() - wall_start) * 1000.0
        wall = time.perf_counter() - wall_start

        seqs: torch.Tensor = result["sequences"]        # (B, prompt_padded + gen)
        lps = result.get("logprobs")                     # (B, gen) if requested

        B = seqs.size(0)
        # The engine left-pads all prompts to `max(prompt_lens)` before prefill;
        # the generated region starts at that column for every row. For bsz=1
        # the engine may stop early at EOS, so seqs.size(1) ≠ prompt+max_new_tokens.
        # Using max(prompt_lens) is correct regardless.
        padded_prompt_len = max(prompt_lens)

        outs: list[GenerationOutput] = []
        per_row_gpu = gpu_ms / 1000.0 / max(B, 1)
        per_row_wall = wall / max(B, 1)

        for i in range(B):
            gen_ids = seqs[i, padded_prompt_len:].tolist()
            # Truncate at engine-level EOS first (robust across tokenizers).
            eos_set = self._engine.eos_token_ids
            trimmed: list[int] = []
            for tok in gen_ids:
                if tok in eos_set:
                    break
                trimmed.append(tok)

            text = self._decode(trimmed) if trimmed else ""

            # Stop-string post-hoc truncation (engine only checks at bsz=1).
            matched_stop: str | None = None
            if stop:
                earliest = len(text)
                for s in stop:
                    k = text.find(s)
                    if k >= 0 and k < earliest:
                        earliest = k
                        matched_stop = s
                text = text[:earliest]

            finish = "length" if len(trimmed) >= max_new_tokens and matched_stop is None else "stop"
            out_logprobs = None
            if return_logprobs and lps is not None:
                # Align logprobs to the kept prefix only.
                out_logprobs = lps[i, : len(trimmed)].tolist()

            outs.append(GenerationOutput(
                text=text,
                token_ids=trimmed,
                logprobs=out_logprobs,
                finish_reason=finish,
                stop_reason=matched_stop,
                gpu_seconds=per_row_gpu,
                wall_seconds=per_row_wall,
                error=None,
            ))
        return outs

    # -----------------------------------------------------------------------
    # MCQ logprob scoring
    # -----------------------------------------------------------------------

    def score_choices(self, prompt: str, choices: list[str]) -> list[float]:
        """Sum-logprob of each `choice` under `prompt` via teacher-forced forward.

        Tokenizes `prompt + choice` jointly and sums log-probs over the tokens
        that fall in the `choice` region, under the preceding context.
        """
        if not choices:
            return []

        device = self._engine.device
        prompt_ids = self._tok.encode(prompt).ids
        prompt_len = len(prompt_ids)

        scores: list[float] = []
        for choice in choices:
            full_ids = self._tok.encode(prompt + choice).ids
            full = torch.tensor([full_ids], dtype=torch.long, device=device)
            out = self._engine.forward_pass(full, return_logprobs=True)
            # logprobs shape: (1, T-1), giving p(next_token | prefix).
            # We want log-p of tokens at positions [prompt_len, full_len); those are
            # predicted from positions [prompt_len-1, full_len-1) in the logprob tensor.
            lp = out["logprobs"][0]                 # (T-1,)
            start = prompt_len - 1
            end = len(full_ids) - 1
            if end <= start:
                # Choice empty after shared-prefix tokenization; treat as worst.
                scores.append(float("-inf"))
                continue
            scores.append(float(lp[start:end].sum().item()))
        return scores
