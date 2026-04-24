"""GSM8K loader + ChatML prompt builder + tiny toy dataset for smoke tests."""
from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Iterator

from reasoning_model.engine.chatml import format_chatml

SYSTEM_PROMPT = (
    "You are a careful math reasoner. First think step by step inside "
    "<think>...</think> tags, then give the final numeric answer in \\boxed{}."
)

_GSM8K_GOLD_RE = re.compile(r"####\s*(-?[\d,\.]+)")


def build_prompt(problem: str) -> str:
    """Return the ChatML-formatted prompt string ready for the tokenizer."""
    return format_chatml(
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": problem},
        ],
        add_generation_prompt=True,
    )


def parse_gsm8k_answer(raw_answer: str) -> str:
    m = _GSM8K_GOLD_RE.search(raw_answer)
    if not m:
        raise ValueError(f"No gold pattern in: {raw_answer!r}")
    return m.group(1).replace(",", "").rstrip(".")


def load_jsonl(path: str | Path) -> list[dict]:
    out: list[dict] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def download_and_cache_gsm8k(cache_dir: str | Path) -> Path:
    """Download GSM8K train split once via huggingface_hub, parse to JSONL."""
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = cache_dir / "gsm8k_train.jsonl"
    if out_path.exists():
        return out_path

    parquet_path = hf_hub_download(
        repo_id="openai/gsm8k",
        repo_type="dataset",
        filename="main/train-00000-of-00001.parquet",
    )
    table = pq.read_table(parquet_path)
    questions = table.column("question").to_pylist()
    answers = table.column("answer").to_pylist()
    with open(out_path, "w") as f:
        for q, a in zip(questions, answers):
            gold = parse_gsm8k_answer(a)
            f.write(json.dumps({"question": q, "gold": gold}) + "\n")
    return out_path


def iter_batches(
    records: list[dict],
    batch_size: int,
    *,
    shuffle: bool = True,
    seed: int = 0,
) -> Iterator[tuple[list[str], list[str]]]:
    """Yield (prompts, golds) forever. The trainer stops when step hits total_steps."""
    rng = random.Random(seed)
    order = list(range(len(records)))
    while True:
        if shuffle:
            rng.shuffle(order)
        for i in range(0, len(order) - batch_size + 1, batch_size):
            idxs = order[i : i + batch_size]
            prompts = [build_prompt(records[j]["question"]) for j in idxs]
            golds = [records[j]["gold"] for j in idxs]
            yield prompts, golds


def toy_dataset() -> list[dict]:
    """Hardcoded tiny dataset for CPU/GPU smoke tests — no network."""
    return [
        {"question": "What is 2 + 3?", "gold": "5"},
        {"question": "What is 7 * 8?", "gold": "56"},
        {"question": "What is 15 - 9?", "gold": "6"},
        {"question": "What is 12 / 4?", "gold": "3"},
        {"question": "What is 9 + 6?", "gold": "15"},
        {"question": "What is 5 * 5?", "gold": "25"},
        {"question": "What is 20 - 7?", "gold": "13"},
        {"question": "What is 100 / 10?", "gold": "10"},
    ]
