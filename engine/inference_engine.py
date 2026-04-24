"""
Unified batched autoregressive inference engine.

A single `InferenceEngine` base class, with thin subclasses for model-specific
quirks:

    Gemma4InferenceEngine   — default behaviour (BOS prepending if the
                              caller passes an HF tokenizer).
    Qwen3_5InferenceEngine  — auto-registers the ChatML `<|im_end|>` token as
                              EOS and adds a `chat()` helper.

Both subclasses share the same `.generate` / `.forward_pass` interface, so RL
trainers and batched-rollout code can swap models without changes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from reasoning_model.engine.chatml import format_chatml
from reasoning_model.engine.generate import _sample_next, left_pad_sequences


class InferenceEngine:
    """Batched greedy/sampling decoder with KV-cache reuse and log-prob extraction."""

    def __init__(
        self,
        model: nn.Module,
        config: Any,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
        tokenizer: Any = None,
    ):
        self.model = model
        self.config = config
        self.device = device
        self.dtype = dtype
        self.tokenizer = tokenizer
        self.model.eval()

        text_cfg = config.get_text_config() if hasattr(config, "get_text_config") else config
        self.text_config = text_cfg
        self.pad_token_id = text_cfg.pad_token_id
        cfg_eos = text_cfg.eos_token_id
        self.eos_token_id = cfg_eos
        if isinstance(cfg_eos, list):
            self.eos_token_ids: set[int] = set(cfg_eos)
        elif cfg_eos is not None:
            self.eos_token_ids = {cfg_eos}
        else:
            self.eos_token_ids = set()

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str | Path,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        *,
        compile_mode: Optional[str] = None,
        load_tokenizer: bool = True,
    ) -> "InferenceEngine":
        """Load weights + (optionally) tokenizer from a HF-style checkpoint dir.

        `compile_mode` wraps the model with `torch.compile` for ~3.4× decode speedup;
        "default" is safe, "reduce-overhead"/"max-autotune" are more aggressive.
        """
        from reasoning_model.engine.loader import load_config, load_pretrained

        model_dir = Path(model_dir)
        config = load_config(model_dir)
        model = load_pretrained(model_dir, config=config, dtype=dtype, device=device, strict=False)

        tokenizer = None
        if load_tokenizer:
            tok_path = model_dir / "tokenizer.json"
            if tok_path.exists():
                try:
                    from tokenizers import Tokenizer
                    tokenizer = Tokenizer.from_file(str(tok_path))
                except Exception:
                    tokenizer = None

        if compile_mode is not None:
            torch._dynamo.config.recompile_limit = max(64, torch._dynamo.config.recompile_limit)
            model = torch.compile(model, mode=compile_mode, fullgraph=False)

        return cls(model, config, torch.device(device), dtype, tokenizer=tokenizer)

    # ---------------------------------------------------------------------
    # Tokenization helpers
    # ---------------------------------------------------------------------

    @staticmethod
    def _encode(tokenizer: Any, text: str) -> List[int]:
        """Return token IDs for `text`, handling both tokenizer flavours:

        - `tokenizers.Tokenizer` (fast, from `tokenizer.json`): `encode(text)`
          returns an Encoding object exposing `.ids`.
        - `transformers.PreTrainedTokenizer(Fast)`: `encode(text, add_special_tokens=False)`
          returns `list[int]` directly.
        """
        try:
            from tokenizers import Tokenizer as _FastTokenizer
            if isinstance(tokenizer, _FastTokenizer):
                return tokenizer.encode(text).ids
        except ImportError:
            pass
        return tokenizer.encode(text, add_special_tokens=False)

    def _prepare_input_ids(
        self,
        prompts: List[str] | List[List[int]] | torch.Tensor,
        tokenizer: Any = None,
    ) -> torch.Tensor:
        if isinstance(prompts, torch.Tensor):
            return prompts.to(self.device)

        if isinstance(prompts[0], str):
            tok = tokenizer if tokenizer is not None else self.tokenizer
            if tok is None:
                raise ValueError("string prompts require a tokenizer")
            token_lists = [self._encode(tok, p) for p in prompts]
            bos = getattr(tok, "bos_token_id", None)
            if bos is not None:
                token_lists = [
                    ([bos] + t) if (not t or t[0] != bos) else t
                    for t in token_lists
                ]
        else:
            token_lists = list(prompts)

        return left_pad_sequences(
            [torch.tensor(t, dtype=torch.long, device=self.device) for t in token_lists],
            padding_value=self.pad_token_id or 0,
        )

    def _autocast(self):
        """Mixed-precision context that is a no-op on CPU."""
        return torch.amp.autocast("cuda", dtype=self.dtype, enabled=self.device.type == "cuda")

    # ---------------------------------------------------------------------
    # Generation
    # ---------------------------------------------------------------------

    @torch.no_grad()
    def generate(
        self,
        prompts: List[str] | List[List[int]] | torch.Tensor,
        max_new_tokens: int = 128,
        do_sample: bool = False,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 1.0,
        eos_token_id: Optional[int | list[int]] = None,
        return_logprobs: bool = False,
        tokenizer: Any = None,
        on_token: Optional[Callable[[int], None]] = None,
    ) -> dict:
        """Generate completions for a batch of prompts.

        Returns a dict with `sequences` (B, prompt+generated), `attention_mask`
        (B, ...), and optionally `logprobs` (B, generated_len).

        Early-break on EOS is only applied for `batch_size == 1`; batched calls
        run the full `max_new_tokens` (subclasses may override for GPU-side stop).
        """
        input_ids = self._prepare_input_ids(prompts, tokenizer=tokenizer)
        bsz, _ = input_ids.shape

        eos_set = set(self.eos_token_ids)
        if isinstance(eos_token_id, int):
            eos_set.add(eos_token_id)
        elif eos_token_id:
            eos_set.update(eos_token_id)

        with self._autocast():
            out = self.model(input_ids=input_ids, use_cache=True)
        cache = out.past_key_values
        next_logits = out.logits[:, -1, :]

        all_ids = input_ids
        generated_logprobs = [] if return_logprobs else None

        for _ in range(max_new_tokens):
            next_token = _sample_next(next_logits, do_sample, temperature, top_k, top_p)
            all_ids = torch.cat([all_ids, next_token], dim=-1)

            if return_logprobs:
                lp = F.log_softmax(next_logits.float(), dim=-1)
                generated_logprobs.append(lp.gather(-1, next_token).squeeze(-1))

            if on_token is not None and bsz == 1:
                on_token(int(next_token.item()))

            if bsz == 1 and eos_set and int(next_token.item()) in eos_set:
                break

            with self._autocast():
                out = self.model(input_ids=next_token, past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            next_logits = out.logits[:, -1, :]

        attention_mask = torch.ones_like(all_ids, dtype=torch.bool)
        if self.pad_token_id is not None:
            attention_mask = all_ids != self.pad_token_id

        result = {"sequences": all_ids, "attention_mask": attention_mask}
        if return_logprobs:
            result["logprobs"] = torch.stack(generated_logprobs, dim=1)
        return result

    @torch.no_grad()
    def forward_pass(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        *,
        return_logprobs: bool = True,
        return_hidden_states: bool = False,
    ) -> dict:
        """Teacher-forced forward with per-token log-probs (no decode loop)."""
        input_ids = input_ids.to(self.device)
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)

        with self._autocast():
            out = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
                output_hidden_states=return_hidden_states,
            )

        result: dict = {"logits": out.logits}
        if return_logprobs:
            shift_logits = out.logits[:, :-1, :].float()
            shift_labels = input_ids[:, 1:]
            log_probs = F.log_softmax(shift_logits, dim=-1)
            result["logprobs"] = log_probs.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)
        if return_hidden_states and hasattr(out, "hidden_states"):
            result["hidden_states"] = out.hidden_states
        return result

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    def __repr__(self) -> str:
        n = self.count_parameters() / 1e9
        compiled = "compiled" if "OptimizedModule" in type(self.model).__name__ else "eager"
        return (
            f"<{type(self).__name__} {n:.2f}B params {compiled} "
            f"on {self.device} dtype={self.dtype}>"
        )


class Gemma4InferenceEngine(InferenceEngine):
    """Batched inference for Gemma 4 (text-only or multimodal text path)."""


class Qwen3_5InferenceEngine(InferenceEngine):
    """Batched inference for Qwen 3.5; adds ChatML EOS and chat() helper."""

    def __init__(
        self,
        model: nn.Module,
        config: Any,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
        tokenizer: Any = None,
    ):
        super().__init__(model, config, device, dtype, tokenizer=tokenizer)
        # Qwen chat models stop on `<|im_end|>` (ChatML), distinct from config EOS.
        if tokenizer is not None and hasattr(tokenizer, "token_to_id"):
            im_end = tokenizer.token_to_id("<|im_end|>")
            if im_end is not None:
                self.eos_token_ids.add(im_end)

    @torch.no_grad()
    def chat(
        self,
        messages: list[dict],
        *,
        max_new_tokens: int = 256,
        do_sample: bool = True,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 0,
        stream: bool = False,
    ) -> str:
        """Format `messages` as ChatML, generate a reply, return the decoded text."""
        if self.tokenizer is None:
            raise ValueError("chat() requires a tokenizer")

        prompt = format_chatml(messages, add_generation_prompt=True)
        prompt_ids = self._encode(self.tokenizer, prompt)
        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)

        on_token = None
        if stream:
            def on_token(tid: int):
                print(self.tokenizer.decode([tid]), end="", flush=True)

        out = self.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            on_token=on_token,
        )
        new_ids = out["sequences"][0, input_ids.size(1):].tolist()
        if stream:
            print()
        return self.tokenizer.decode(new_ids)
