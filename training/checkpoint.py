"""Save policy weights in HF-safetensors format so the existing
Qwen3_5InferenceEngine.from_pretrained can round-trip them, plus save/restore
trainer state (optimizer, scheduler, step, rng) separately."""
from __future__ import annotations

import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file


def save_policy(
    model: torch.nn.Module,
    src_checkpoint_dir: str | Path,
    dst_dir: str | Path,
    *,
    tie_word_embeddings: bool,
) -> Path:
    """Write {dst_dir}/{config.json, tokenizer.json, model.safetensors}.

    Copies config + tokenizer from `src_checkpoint_dir` (they don't change
    during RL training). Omits `lm_head.weight` from the state dict when
    `tie_word_embeddings=True` to match HF convention and keep safetensors
    happy (it forbids shared-storage entries).
    """
    dst = Path(dst_dir)
    dst.mkdir(parents=True, exist_ok=True)
    src = Path(src_checkpoint_dir)

    for name in (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "generation_config.json",
        "special_tokens_map.json",
    ):
        p = src / name
        if p.exists():
            shutil.copy2(p, dst / name)

    state_dict = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    if tie_word_embeddings and "lm_head.weight" in state_dict:
        del state_dict["lm_head.weight"]

    save_file(state_dict, str(dst / "model.safetensors"))
    return dst


def save_trainer_state(
    path: str | Path,
    *,
    optimizer,
    scheduler,
    step: int,
    cfg_dict: dict,
) -> None:
    state = {
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "step": step,
        "cfg": cfg_dict,
        "rng_cpu": torch.get_rng_state(),
        "rng_cuda": (
            torch.cuda.get_rng_state_all()
            if torch.cuda.is_available()
            else None
        ),
    }
    torch.save(state, path)


def load_trainer_state(path: str | Path, *, optimizer, scheduler) -> int:
    state = torch.load(path, map_location="cpu", weights_only=False)
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    torch.set_rng_state(state["rng_cpu"])
    if state.get("rng_cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["rng_cuda"])
    return int(state["step"])
