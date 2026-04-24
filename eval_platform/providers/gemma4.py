"""
Gemma4 Provider — wraps `reasoning_model.engine.Gemma4InferenceEngine`.

Differences from the Qwen3.5 provider:
  * Gemma uses its OWN chat template, not ChatML:
        <start_of_turn>user\\n{content}<end_of_turn>\\n<start_of_turn>model\\n
    These markers are tokenized as plain text in this particular Gemma4-E2B-IT
    tokenizer (not atomic special tokens), so we stop on the literal string.
  * The engine holds no tokenizer on `self`; `generate()` takes it as an argument.
  * Gemma tokenizer needs BOS prepended; engine does that automatically.
  * Uses `transformers.AutoTokenizer` because the engine calls
    `tokenizer.encode(p, add_special_tokens=False)` and `tokenizer.bos_token_id`.

Phase 0: text-only. Multimodal (vision/audio) lands in Phase 5 when we extend
the engine with `chat_with_images()`.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from reasoning_model.eval_platform.providers.base import GenerationOutput, Prompt

import sys as _sys
if "/workspace" not in _sys.path:
    _sys.path.insert(0, "/workspace")

from reasoning_model.engine import Gemma4InferenceEngine  # type: ignore


# ---------------------------------------------------------------------------
# Hashing (same as Qwen provider)
# ---------------------------------------------------------------------------

def _hash_file(path: Path, _buf: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(_buf), b""):
            h.update(chunk)
    return h.hexdigest()


def _hash_weights(model_dir: Path) -> str:
    shards = sorted(model_dir.glob("*.safetensors*"))
    shards = [s for s in shards if not s.name.endswith(".index.json")]
    if not shards:
        raise FileNotFoundError(f"no safetensors shards in {model_dir}")
    per = [f"{s.name}:{_hash_file(s)}" for s in shards]
    return hashlib.sha256("|".join(per).encode()).hexdigest()


# ---------------------------------------------------------------------------
# Chat template
# ---------------------------------------------------------------------------

# Canonical Gemma instruction-tuned chat format. System messages are not
# directly supported by Gemma's template; we fold the system prompt into
# the first user turn, which is what HuggingFace's reference `apply_chat_template`
# does for Gemma-family models.
# Gemma IT models signal end-of-response with `<end_of_turn>`. In this particular
# Gemma4-E2B-IT tokenizer, the emitted tokens decode to several surface forms
# depending on how the vocab was built; we truncate at the earliest of them.
_GEMMA_STOPS = ["<end_of_turn>", "<turn|>", "<start_of_turn>"]


def _render_gemma_chat(system: str, user: str) -> str:
    user_body = f"{system}\n\n{user}" if system else user
    return (
        f"<start_of_turn>user\n{user_body}<end_of_turn>\n"
        f"<start_of_turn>model\n"
    )


# ---------------------------------------------------------------------------
# Provider
# ---------------------------------------------------------------------------

DEFAULT_SYSTEM = "You are a helpful assistant."


class Gemma4Provider:
    """Concrete Provider for Gemma4 (text-only path in Phase 0)."""

    def __init__(
        self,
        engine: Gemma4InferenceEngine,
        tokenizer,
        *,
        model_sha: str,
        tokenizer_sha: str,
        provider_name: str = "gemma4",
        system_prompt: str = DEFAULT_SYSTEM,
        max_context: int = 4096,
        max_batch: int = 4,
    ):
        self._engine = engine
        self._tok = tokenizer
        self._system_prompt = system_prompt
        self._max_batch = max_batch

        self.name = provider_name
        self.model_sha = model_sha
        self.tokenizer_sha = tokenizer_sha
        self.max_context = max_context

        scaffold_cfg = {"kind": "plain", "system_prompt": system_prompt, "family": "gemma4"}
        self.scaffold_sha = hashlib.sha256(
            json.dumps(scaffold_cfg, sort_keys=True).encode()
        ).hexdigest()

    # -----------------------------------------------------------------------

    @classmethod
    def from_checkpoint(
        cls,
        model_dir: str | Path,
        *,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        compile_mode: str | None = None,  # accepted for API parity with Qwen; engine ignores it
        system_prompt: str = DEFAULT_SYSTEM,
        max_context: int = 4096,
        max_batch: int = 4,
    ) -> "Gemma4Provider":
        # `compile_mode` is accepted for uniform CLI; Gemma engine doesn't compile in Phase 0.
        del compile_mode

        from transformers import AutoTokenizer  # noqa: E402

        model_dir = Path(model_dir)
        model_sha = _hash_weights(model_dir)
        tok_path = model_dir / "tokenizer.json"
        tokenizer_sha = _hash_file(tok_path)

        engine = Gemma4InferenceEngine.from_pretrained(str(model_dir), device=device, dtype=dtype)
        tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        return cls(
            engine, tokenizer,
            model_sha=model_sha, tokenizer_sha=tokenizer_sha,
            system_prompt=system_prompt, max_context=max_context, max_batch=max_batch,
        )

    # -----------------------------------------------------------------------
    # Tokenization helpers
    # -----------------------------------------------------------------------

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        return len(self._tok.encode(text, add_special_tokens=False))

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
        text_prompts: list[str] = []
        for p in prompts:
            if isinstance(p, str):
                text_prompts.append(p)
            else:
                raise NotImplementedError("multimodal prompts land in Phase 5")

        chatml = [_render_gemma_chat(self._system_prompt, t) for t in text_prompts]
        do_sample = temperature > 0.0

        # Always stop on Gemma's end-of-turn markers in addition to caller's stop list.
        stop_effective = list(stop or []) + _GEMMA_STOPS

        flat: list[str] = []
        flat_map: list[int] = []
        for i, c in enumerate(chatml):
            for _ in range(max(1, n)):
                flat.append(c)
                flat_map.append(i)

        outputs_flat: list[GenerationOutput] = []
        for start in range(0, len(flat), self._max_batch):
            batch = flat[start : start + self._max_batch]
            outputs_flat.extend(
                self._generate_one_batch(
                    batch,
                    max_new_tokens=max_new_tokens,
                    do_sample=do_sample,
                    temperature=max(temperature, 1e-5),
                    top_p=top_p,
                    stop=stop_effective,
                    seed=seed,
                    return_logprobs=return_logprobs,
                )
            )

        grouped: list[list[GenerationOutput]] = [[] for _ in prompts]
        for out, pi in zip(outputs_flat, flat_map):
            grouped[pi].append(out)
        return grouped

    def _generate_one_batch(
        self,
        prompts_rendered: list[str],
        *,
        max_new_tokens: int,
        do_sample: bool,
        temperature: float,
        top_p: float,
        stop: list[str],
        seed: int | None,
        return_logprobs: bool,
    ) -> list[GenerationOutput]:
        if seed is not None:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

        # Pre-tokenize to know per-row prompt length AFTER the engine's auto-BOS
        # prepend. For a single prompt at bsz=1, engine left-padding is a no-op,
        # so prompt_len_after_engine = original_ids + 1 (BOS).
        per_row_ids = [self._tok.encode(p, add_special_tokens=False) for p in prompts_rendered]
        bos_id = self._tok.bos_token_id
        if bos_id is not None:
            per_row_ids = [
                ([bos_id] + ids) if (not ids or ids[0] != bos_id) else ids
                for ids in per_row_ids
            ]
        prompt_lens = [len(ids) for ids in per_row_ids]

        wall_start = time.perf_counter()
        use_cuda_event = torch.cuda.is_available() and self._engine.device.type == "cuda"
        if use_cuda_event:
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()

        try:
            result = self._engine.generate(
                prompts_rendered,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                temperature=temperature,
                top_p=top_p,
                return_logprobs=return_logprobs,
                tokenizer=self._tok,
            )
        except Exception as e:
            wall = time.perf_counter() - wall_start
            return [
                GenerationOutput(text="", token_ids=[], logprobs=None,
                                 finish_reason="error", stop_reason=None,
                                 gpu_seconds=0.0, wall_seconds=wall, error=str(e))
                for _ in prompts_rendered
            ]

        if use_cuda_event:
            ev1.record()
            torch.cuda.synchronize()
            gpu_ms = ev0.elapsed_time(ev1)
        else:
            gpu_ms = (time.perf_counter() - wall_start) * 1000.0
        wall = time.perf_counter() - wall_start

        seqs: torch.Tensor = result["sequences"]
        lps = result.get("logprobs")

        B = seqs.size(0)
        padded_prompt_len = max(prompt_lens)

        outs: list[GenerationOutput] = []
        per_row_gpu = gpu_ms / 1000.0 / max(B, 1)
        per_row_wall = wall / max(B, 1)

        for i in range(B):
            gen_ids = seqs[i, padded_prompt_len:].tolist()
            eos_set = self._engine.eos_token_ids
            trimmed: list[int] = []
            for tok in gen_ids:
                if tok in eos_set:
                    break
                trimmed.append(tok)

            text = self._tok.decode(trimmed, skip_special_tokens=False) if trimmed else ""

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
        if not choices:
            return []

        device = self._engine.device
        bos_id = self._tok.bos_token_id
        prompt_ids = self._tok.encode(prompt, add_special_tokens=False)
        if bos_id is not None and (not prompt_ids or prompt_ids[0] != bos_id):
            prompt_ids = [bos_id] + prompt_ids
        prompt_len = len(prompt_ids)

        scores: list[float] = []
        for choice in choices:
            full_ids = self._tok.encode(prompt + choice, add_special_tokens=False)
            if bos_id is not None and (not full_ids or full_ids[0] != bos_id):
                full_ids = [bos_id] + full_ids
            full = torch.tensor([full_ids], dtype=torch.long, device=device)
            out = self._engine.forward_pass(full)
            logits = out["logits"][0]           # (T, V)
            # Compute logprobs over next-token at each position: positions [prompt_len-1, full_len-1)
            # predict tokens [prompt_len, full_len).
            log_probs = F.log_softmax(logits[:-1].float(), dim=-1)
            target = torch.tensor(full_ids[1:], dtype=torch.long, device=device)
            tok_lp = log_probs.gather(-1, target.unsqueeze(-1)).squeeze(-1)  # (T-1,)
            start = prompt_len - 1
            end = len(full_ids) - 1
            if end <= start:
                scores.append(float("-inf"))
                continue
            scores.append(float(tok_lp[start:end].sum().item()))
        return scores
