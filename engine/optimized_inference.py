"""
Optimized Gemma 4 inference with `StaticCache` + `torch.compile`.

Differences from the base engine:
    * Pre-allocated `StaticCache` — fixed shapes, compile-friendly, no torch.cat.
    * `torch.compile(mode=compile_mode)` — kernel fusion; `reduce-overhead`
      wraps the forward in CUDA graphs.
    * GPU-side EOS tracking with a `finished` mask — batched early-exit
      without a `.item()` sync on every token.
    * Streaming (`on_token`) is disabled while compiled because it forces a
      GPU→CPU sync each step.

Caveats:
    * `compile_mode` pays a 30–60 s compilation on the first forward — warm up
      before benchmarking.
    * `prompt_len + max_new_tokens` must fit inside `max_cache_len`.
"""

from __future__ import annotations

from typing import Callable, List, Optional

import torch
import torch.nn.functional as F
from torch import nn

from transformers.cache_utils import StaticCache

from reasoning_model.configs.gemma4 import Gemma4Config, Gemma4TextConfig
from reasoning_model.engine.generate import _sample_next
from reasoning_model.engine.inference_engine import Gemma4InferenceEngine


class OptimizedGemma4InferenceEngine(Gemma4InferenceEngine):
    """High-performance Gemma4 engine with StaticCache and torch.compile."""

    def __init__(
        self,
        model: nn.Module,
        config: Gemma4Config | Gemma4TextConfig,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
        *,
        compile_mode: Optional[str] = None,
        max_cache_len: int = 4096,
    ):
        self._compile_mode = compile_mode
        if compile_mode is not None:
            # Cache object mutation causes graph breaks, so we accept many recompilations.
            torch._dynamo.config.recompile_limit = 64
            torch._dynamo.config.cache_size_limit = 128
            model = torch.compile(model, mode=compile_mode, fullgraph=False, dynamic=True)
        super().__init__(model, config, device, dtype)
        self.max_cache_len = max_cache_len

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        *,
        compile_mode: Optional[str] = None,
        max_cache_len: int = 4096,
    ) -> "OptimizedGemma4InferenceEngine":
        from reasoning_model.engine.loader import load_config, load_pretrained

        config = load_config(model_dir)
        model = load_pretrained(model_dir, config=config, dtype=dtype, device=device, strict=False)
        return cls(
            model, config, torch.device(device), dtype,
            compile_mode=compile_mode, max_cache_len=max_cache_len,
        )

    def _build_static_cache(self, batch_size: int) -> StaticCache:
        text_cfg = (
            self.config.get_text_config(decoder=True)
            if hasattr(self.config, "get_text_config")
            else self.config
        )
        return StaticCache(
            config=text_cfg,
            max_cache_len=self.max_cache_len,
            batch_size=batch_size,
            device=self.device,
            dtype=self.dtype,
        )

    @torch.no_grad()
    def generate(
        self,
        prompts: List[str] | List[List[int]] | torch.Tensor,
        max_new_tokens: int = 128,
        do_sample: bool = True,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 1.0,
        eos_token_id: Optional[int] = None,
        return_logprobs: bool = False,
        tokenizer=None,
        on_token: Optional[Callable[[int], None]] = None,
    ) -> dict:
        input_ids = self._prepare_input_ids(prompts, tokenizer=tokenizer)
        batch_size, prompt_len = input_ids.shape
        total_len = prompt_len + max_new_tokens
        if total_len > self.max_cache_len:
            raise ValueError(
                f"prompt_len ({prompt_len}) + max_new_tokens ({max_new_tokens}) = "
                f"{total_len} exceeds max_cache_len ({self.max_cache_len})"
            )

        eos_set = set(self.eos_token_ids)
        if eos_token_id is not None:
            eos_set.add(eos_token_id)
        eos_tensor = (
            torch.tensor(sorted(eos_set), dtype=torch.long, device=self.device)
            if eos_set else None
        )
        pad_id = self.pad_token_id or 0

        cache = self._build_static_cache(batch_size)
        with self._autocast():
            out = self.model(input_ids=input_ids, past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        next_logits = out.logits[:, -1, :]

        all_ids = input_ids
        generated_logprobs = [] if return_logprobs else None
        finished = torch.zeros(batch_size, dtype=torch.bool, device=self.device)
        # CPU sync per step defeats the purpose when compiled.
        allow_streaming = on_token is not None and batch_size == 1 and self._compile_mode is None

        for _ in range(max_new_tokens):
            next_token = _sample_next(next_logits, do_sample, temperature, top_k, top_p)

            if eos_tensor is not None:
                next_token = torch.where(
                    finished.unsqueeze(-1),
                    torch.full_like(next_token, pad_id),
                    next_token,
                )

            all_ids = torch.cat([all_ids, next_token], dim=-1)

            if return_logprobs:
                lp = F.log_softmax(next_logits.float(), dim=-1)
                tlp = lp.gather(-1, next_token).squeeze(-1)
                if eos_tensor is not None:
                    tlp = torch.where(finished, torch.zeros_like(tlp), tlp)
                generated_logprobs.append(tlp)

            if allow_streaming:
                on_token(int(next_token.item()))

            if eos_tensor is not None:
                finished = finished | (next_token == eos_tensor.view(1, -1)).any(dim=-1)
                if finished.all():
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
