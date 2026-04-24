# reasoning_model

Standalone PyTorch implementations of frontier LLMs (Qwen3.5, Gemma4) with
**no runtime dependency on `transformers`** — just PyTorch + tokenizers +
safetensors. Loads stock HF checkpoints unchanged.

On top of the model layer, a from-scratch **GRPO (DeepSeek-R1 style) RL
training pipeline** for math reasoning.

## What's inside

```
models/         Qwen3.5 + Gemma4 from-scratch PyTorch (loads HF safetensors)
configs/        @dataclass configs per model, preset factories
engine/         batched inference engine with KV cache, ChatML, log-probs
training/       GRPO trainer: rollout → reward → advantage → PPO update
cli/            argparse entrypoints (infer, chat, train_grpo, bench, ...)
tests/          unit + integration tests
dev/            experiment reports (markdown)
bench/          benchmarking harness
```

## Install

```bash
pip install torch safetensors tokenizers huggingface_hub pyarrow wandb pytest
```

That's it. No `transformers`, no `trl`, no `deepspeed`.

## Inference

```python
import torch
from reasoning_model import Qwen3_5InferenceEngine

engine = Qwen3_5InferenceEngine.from_pretrained(
    "/path/to/Qwen3.5-0.8B", device="cuda", dtype=torch.bfloat16,
)
reply = engine.chat([{"role": "user", "content": "Explain RoPE."}])
print(reply)
```

Or CLI:
```bash
python -m reasoning_model.cli.chat --checkpoint /path/to/Qwen3.5-0.8B
python -m reasoning_model.cli.infer real /path/to/Qwen3.5-0.8B --prompt "Hello"
```

## GRPO training

DeepSeek-R1 recipe: sample **G** completions per prompt, group-normalize
rewards into advantages, PPO-clipped surrogate + k3 KL to frozen reference.
Rule-based rewards (format + accuracy) — no reward model.

```bash
# Smoke test (toy 8-problem dataset, ~90 s):
python -m reasoning_model.cli.train_grpo \
  --checkpoint /path/to/Qwen3.5-0.8B \
  --dataset toy --total-steps 15 --group-size 4 --prompt-batch 2 \
  --max-new-tokens 96 --lr 3e-6 --warmup-steps 3 \
  --out-dir ./runs/grpo-toy

# Real GSM8K run (set expandable_segments to avoid fp32-logits OOM):
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python -m reasoning_model.cli.train_grpo \
  --checkpoint /path/to/Qwen3.5-0.8B \
  --dataset gsm8k --total-steps 500 --group-size 8 --prompt-batch 4 \
  --max-new-tokens 512 --inner-epochs 4 --micro-bsz 2 \
  --lr 1e-6 --warmup-steps 20 --save-every 50 \
  --out-dir ./runs/grpo-gsm8k
```

### VRAM / time planner

```bash
python -m reasoning_model.training.plan_run --prompt-batch 4 --group-size 8 \
  --max-new-tokens 512 --inner-epochs 4 --micro-bsz 2 --total-steps 500
```

Prints VRAM breakdown (static + KV + activations + fp32-logits transient),
tokens accounting, and wall-clock estimate.

### Monitoring

Each step logs: `reward/{mean,acc_frac,format_frac}`, `adv/{mean,std}`,
`ratio_mean`, `ratio_clip_frac`, `kl_mean`, `entropy`, `grad_norm`,
`resp_len/{mean,p95}`, `eos_frac`, `lr`, losses.

```bash
# Offline plots:
python -m reasoning_model.training.plot_log runs/grpo-gsm8k/train.log

# Qualitative rollout inspection at any checkpoint:
python -m reasoning_model.training.inspect_rollouts \
  --checkpoint runs/grpo-gsm8k/step-50 --prompt "What is 7 * 8?" --gold 56 --G 4

# Held-out eval (50 random GSM8K problems, seed=0):
python -m reasoning_model.training.eval_checkpoint --checkpoint runs/grpo-gsm8k/step-50
```

Optional wandb — set `WANDB_API_KEY` and pass `--wandb-project NAME`.

## Health invariants to check at step 1

- `ratio_mean ≈ 1.000` (policy == rollout policy initially)
- `kl_mean ≈ 0` (reference == policy initially)
- `adv/mean ≈ 0`, `adv/std ≈ 1` (group-normalization working)

If any of these is off, there's a bug in log-prob alignment or ref loading —
fix before training.

## Reports

- [dev/grpo_training_report.md](dev/grpo_training_report.md) — GRPO pipeline,
  Experiment 1 (toy) and 2 (GSM8K) results, core metrics reference.
- [dev/inference_time_scaling_report.md](dev/inference_time_scaling_report.md) —
  CoT / self-consistency / self-refinement on GSM8K.

## Tests

```bash
pytest reasoning_model/tests/ -q
```

## License / provenance

Model implementations adapted from publicly released Qwen3.5 and Gemma4
checkpoints. GRPO trainer written from scratch following the DeepSeek-R1
paper recipe.
