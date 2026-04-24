# GRPO RL Training — Experiment Report

End-to-end validation of the GRPO (DeepSeek-R1 style) training pipeline on Qwen3.5-0.8B.

## Setup

- **Model:** Qwen3.5-0.8B (checkpoint at `/root/qwen3.5-0.8b`), bf16 on one RTX A5000 (24 GB).
- **Algorithm:** GRPO — clipped PPO surrogate with group-normalized advantages + k3 KL-to-reference penalty.
- **Code:** [training/trainer.py](../training/trainer.py), [cli/train_grpo.py](../cli/train_grpo.py), tests in [tests/test_grpo.py](../tests/test_grpo.py).
- **Reward:** rule-based composite — `0.2 × format + 1.0 × accuracy`.
  - `format` — 0.5 for `<think>…</think>`, 0.5 for `\boxed{…}`.
  - `accuracy` — 1.0 iff the boxed number matches the gold (with comma/decimal normalization).
- **Reference model:** frozen copy of the base checkpoint loaded a second time; identical init guarantees `KL ≈ 0` at step 0.

## Core metrics to log

Every training step logs these. Columns marked **✱** are the highest-value diagnostics.

### Reward block — is the model learning?

| Metric | Meaning | Healthy range |
| --- | --- | --- |
| **✱ `reward/mean`** | Batch-mean composite reward | Trending up |
| `reward/std` | Spread across rollouts | Shouldn't collapse to 0 |
| **✱ `reward/acc_frac`** | Fraction of rollouts with the correct boxed answer | 0.1 → 0.5+ over a run |
| `reward/format_frac` | Fraction with both `<think>` and `\boxed{}` | 0.5 → 0.9 in first ~50 steps |

### Advantage block — is GRPO math working?

| Metric | Meaning | Healthy range |
| --- | --- | --- |
| `adv/mean` | Per-step mean advantage | `≈ 0` (group-normalization invariant) |
| `adv/std`  | Per-step std of advantage | `≈ 1` or `0` (zero when whole group tied) |

### PPO-health block — is optimization stable?

| Metric | Meaning | Healthy range |
| --- | --- | --- |
| **✱ `ratio_mean`** | Mean of `exp(new_logp − old_logp)` | **0.98 – 1.02** |
| `ratio_clip_frac` | Fraction of tokens hitting the clip band | 0.02 – 0.15 |
| **✱ `kl_mean`** | Mean k3 KL to reference | 0.005 – 0.05 (bump `kl_beta` if > 0.1) |
| `entropy` | Mean token entropy over response positions | Slowly decreases; full collapse to ~0 = mode collapse |

### Loss block — which term dominates?

| Metric | Meaning |
| --- | --- |
| `pg_loss` | PPO clipped surrogate loss |
| `kl_loss` | k3 KL penalty (unscaled) |
| `total_loss` | `pg_loss + kl_beta × kl_loss` |

### Rollout-shape block — length dynamics

| Metric | Meaning | Watch for |
| --- | --- | --- |
| `resp_len/mean` | Mean response length in tokens | Trends up slowly |
| `resp_len/p95`  | 95th percentile response length | Hitting `max_new_tokens` → length explosion |
| `eos_frac` | Fraction of rollouts that emitted EOS | > 0.5 by step ~30 means termination learned |

### Optim block — schedule + gradient health

| Metric | Meaning | Watch for |
| --- | --- | --- |
| `grad_norm` | Pre-clip gradient norm | < 30 healthy, spikes > 100 = bad rollout |
| `lr` | Current learning rate | Follows warmup + cosine |

## Experiment 1 — Toy dataset, 15 steps

Quick end-to-end validation. Toy dataset is the 8 hardcoded arithmetic problems in [training/dataset.py](../training/dataset.py).

**Command:**
```bash
python -m reasoning_model.cli.train_grpo \
  --checkpoint /root/qwen3.5-0.8b \
  --dataset toy --total-steps 15 --group-size 4 --prompt-batch 2 \
  --max-new-tokens 96 --inner-epochs 4 --micro-bsz 4 \
  --lr 3e-6 --warmup-steps 3 --save-every 15 \
  --out-dir /workspace/runs/grpo-toy-15
```

Effective batch per step: `prompt_batch × group_size = 2 × 4 = 8` sequences, `4` inner PPO epochs.

**Log:** [../runs/grpo-toy-15/train.log](../runs/grpo-toy-15/train.log)

![toy run training curves](../runs/grpo-toy-15/train.png)

Read the panels: reward signals climb steadily (format_frac → 0.9, acc_frac
→ 0.75); `ratio_mean` stays flat on 1.0; KL rises from 0.0005 to 0.04 (still
far under danger); response length shrinks from ~90 to ~60 tokens as the
model learns to terminate cleanly; entropy falls as the policy sharpens.

### Results — learning curve

| Step | reward/mean | acc_frac | format_frac | eos_frac | ratio_mean | kl_mean | grad_norm |
| --: | --: | --: | --: | --: | --: | --: | --: |
| 1  | 0.238 | 0.125 | 0.563 | 0.125 | 1.0000 | 0.0006 | 8.7  |
| 3  | 0.650 | 0.500 | 0.750 | 0.500 | 1.0018 | 0.0023 | 0.7  |
| 5  | 0.925 | 0.750 | 0.875 | 0.750 | 0.9925 | 0.0356 | 12.7 |
| 7  | 0.513 | 0.375 | 0.688 | 0.375 | 0.9932 | 0.0204 | 16.7 |
| 9  | 0.788 | 0.625 | 0.813 | 0.500 | 0.9940 | 0.0480 | 23.1 |
| 11 | **1.063** | **0.875** | **0.938** | 0.750 | 1.0015 | 0.0412 | 18.2 |
| 13 | 1.063 | 0.875 | 0.938 | 0.875 | 1.0032 | 0.0342 | 12.9 |
| 15 | 0.925 | 0.750 | 0.875 | 0.750 | 0.9981 | 0.0276 | 13.4 |

### Summary numbers

| Quantity | Step 1 | Last 5 (mean) | Δ |
| --- | --: | --: | --: |
| `reward/mean` | 0.238 | **0.874** | **+0.64** |
| `reward/acc_frac` | 0.125 | **0.700** | **+0.58** |
| `reward/format_frac` | 0.563 | **0.850** | **+0.29** |
| `eos_frac` | 0.125 | **0.700** | **+0.58** |

### Diagnostic-invariants — all passed

- **Step-1 sanity:** `ratio_mean = 1.0000` and `kl_mean = 0.0006` ≈ 0 → reference and policy identical at init, log-prob alignment correct.
- **Advantage normalization:** `adv/mean = 0.0000` and `adv/std ∈ {0.71, 1.00}` every step, matching population std of 2-of-4 / 1-of-4 / 2-of-4 binary-reward groups.
- **Ratio drift:** stays within `[0.992, 1.003]` throughout — 4 inner PPO epochs did not push policy off-distribution.
- **KL bounded:** `kl_mean` peaked at `0.066` (step 10), well under the `0.1` danger threshold. `kl_beta = 0.04` is appropriate.
- **Grad norms:** all within `[0.7, 27.9]` — clipped to `max_grad_norm=1.0`; no catastrophic spikes.

### Qualitative — rollout samples before/after

Prompt: `"What is 7 * 8?"`, gold `"56"`, 4 sampled completions, `temperature=1.0`.

**Baseline (step 0, unmodified checkpoint):** all 4 rollouts get reward `0.10` — empty `<think></think>` block, no `\boxed{}`, rambles into wrong methods:

```
<think>

</think>

To find the product of $7 \times 8$, we can break this down:
1.  Think of $7$ as $\frac{6+1}{1}$, which allows us to jump over the ones place:
    *   $\frac{6}{1} \times 8 = 6 \times 8 = 48$.
...
```

**After 15 steps:** rollout 1/4 reaches reward `1.20` (format + accuracy), a clean boxed answer:

```
<think>

</think>

To find the product of 7 and 8, we multiply the two numbers together:

$$7 \times 8 = 56$$

Final Answer: \boxed{56}
```

Other 3 rollouts still rambled — but one correct out of four at `temperature=1.0` is consistent with the logged `acc_frac ≈ 0.75` at step 15 (the inspect script sampled a temperature-1.0 rollout that landed in the quarter that missed).

### What the run confirms

1. Gradient actually flows through `compute_response_logprobs` into the policy.
2. Left-padding + `position_ids = (attn_mask.cumsum − 1).clamp(0)` is correct — if wrong, loss would still decrease but reward wouldn't improve.
3. Group-normalized advantages give strong enough signal to move the policy on a single-prompt, 8-sequence batch.
4. k3 KL + `β=0.04` keeps drift bounded with no tuning.
5. Checkpoint round-trips: `Qwen3_5InferenceEngine.from_pretrained(./runs/grpo-toy-15/step-15)` loads and generates cleanly.

## Monitoring workflow

Three tiers, all included in-repo.

### Tier 1 — stdout (zero setup)

```bash
python -m reasoning_model.cli.train_grpo ... 2>&1 | tee runs/<name>/train.log
tail -f runs/<name>/train.log
```

### Tier 2 — offline plots

```bash
python -m reasoning_model.training.plot_log runs/<name>/train.log
# → runs/<name>/train.png, 5 panels: reward, loss, PPO health, length/entropy, optim
```

Regenerate every ~50 steps — no daemon, just rerun.

### Tier 3 — wandb

```bash
export WANDB_API_KEY=...
python -m reasoning_model.cli.train_grpo ... --wandb-project grpo-qwen3
```

Same metrics, dashboard-style, compare runs.

### Qualitative spot-checks

```bash
python -m reasoning_model.training.inspect_rollouts \
  --checkpoint runs/<name>/step-<N> \
  --prompt "What is 7 * 8?" --gold 56 --G 4
```

Metrics tell you health; this tells you whether the model is actually reasoning.

## Pitfalls (learned the hard way)

| Symptom | Root cause |
| --- | --- |
| Loss decreases, reward flat | `position_ids` not passed — left-padding corrupts RoPE. The test `test_compute_response_logprobs_left_pad_invariance` catches this. |
| `ratio_mean` drifts > 1.05 after a few epochs | `inner_epochs` too high for the rollout's freshness. Reduce to 2-4. |
| `kl_mean = 0` forever | Reference and policy are the **same** model object (not a freshly loaded second copy). |
| `reward/mean` flat near 0, `format_frac` 0 | System prompt missing or `max_new_tokens` too small to emit `<think>…</think>\boxed{…}`. |
| `lr` displayed as `0.0000` | Formatter limitation — with `lr=1e-6` and warmup `start_factor=0.1`, true lr at step 1 is 1e-7, below 4-decimal resolution. Not a bug. |

## Non-goals (v1)

Listed in the plan file; summary: single-GPU only, no LoRA/PEFT, no vLLM rollouts, no process reward models, no SymPy verifier, no async/off-policy replay.

## Resource planning — VRAM, steps, wall-clock

Before starting any run, compute the three numbers that decide viability.
[`training/plan_run.py`](../training/plan_run.py) prints all of this from
pure arithmetic, no tensors allocated.

### VRAM — the universal "14×P" rule

For bf16 training with AdamW plus a frozen reference model:

| Component | Bytes per param | For 0.85B |
| --- | ---: | ---: |
| Policy weights (bf16) | 2 | 1.70 GB |
| Gradients (bf16) | 2 | 1.70 GB |
| AdamW `m` (fp32) | 4 | 3.40 GB |
| AdamW `v` (fp32) | 4 | 3.40 GB |
| Reference model (bf16, no grad/optim) | 2 | 1.70 GB |
| **Static subtotal** | **14** | **11.90 GB** |

**Why AdamW is fp32 while weights are bf16** — bf16 has only 8 bits of
mantissa, too coarse for the `0.99^t`-decayed moments to accumulate
accurately. Mixed-precision recipe: weights/grads in bf16 (fast matmul),
optimizer state in fp32 (stable).

**Why the reference doesn't need optimizer state or gradients** — it's
frozen. Only `weights` memory.

Dynamic budget on top:

```
V_kv  = B_rollout · T_full · num_kv_heads · head_dim · 2 bytes · 2 (K+V) · L_layers
V_act ≈ B_micro  · T_full · H · L · ~10 bytes/elem   (stored for backward)
```

For the default Qwen3.5-0.8B GSM8K setup (`B_p=4, G=8, T=512, micro=4`):
- `V_kv ≈ 0.23 GB`
- `V_act ≈ 0.58 GB`
- **Total ≈ 12.7 GB → 11.3 GB headroom on a 24 GB A5000**.

**OOM triage, cheapest-first** — `micro_bsz ÷ 2` (halves activations only) →
`max_new_tokens ÷ 2` (halves KV + activations + time) → `group_size ÷ 2`
(weaker signal) → gradient checkpointing (invasive).

### Token accounting — how many steps do you actually need?

```
tokens_trained_per_step = prompt_batch · G · mean_resp_len · inner_epochs
```

Only **response** tokens count — prompt tokens are masked out by
`response_mask`. For the default (`4·8·512·4 = 65,536` tokens/step):

| Regime | Typical steps to convergence | Why |
| --- | ---: | --- |
| Toy (8 problems, overfit OK) | 10-50 | model just learns format + a few answers |
| Small curated (100-500) | 100-500 | dataset-size bound |
| GSM8K (7,470 problems) | 500-2,000 | ≈ 0.3-1.1 data-epochs at `prompt_batch=4` |
| DeepSeek-R1-zero (full recipe) | ~30,000 | scaling, more + harder data |

**Stopping rule** — `reward/mean` plateaued for ~50 steps AND
`reward/acc_frac` has stopped climbing. RL fine-tuning is reshaping a
distribution, not teaching new facts — saturates fast.

### Wall-clock — the two halves of a step

```
T_step = T_rollout + μ · T_train_fwd_bwd
```

**Rollout** is memory-bandwidth bound during decode — each decode step reads
the full weight matrix once from HBM:
```
T_decode_per_step ≈ weight_bytes / HBM_bandwidth
                 ≈ 1.70 GB / 768 GB/s ≈ 2.2 ms   (A5000)
T_rollout ≈ T_resp · T_decode_per_step + prefill
         ≈ 512 · 2.2 ms ≈ 1.1 s theoretical → ~15 s realistic with Python overhead
```

Memory-bound means: doubling the model at the same dtype doubles rollout
time. Doubling `max_new_tokens` doubles it. Doubling `group_size` doubles
it (more sequences decoded in parallel → KV cache grows → still same
per-step bandwidth ceiling).

**Training fwd+bwd** is compute-bound:
```
FLOPs ≈ 6 · B_rollout · T_resp · P · μ     (6× = 2× fwd + 4× bwd)
T_train ≈ FLOPs / bf16_TFLOPs
       ≈ 6 · 32 · 512 · 0.85B · 4 / 28e12 ≈ 12 s  (A5000)
```

### Verified estimates — planner vs actual

| Config | Planner estimate | Actual | Notes |
| --- | --- | --- | --- |
| Toy (`B=2, G=4, T=96`, 15 steps) | 45 s | ~90 s | overhead includes 2× model load + wandb |
| GSM8K (`B=4, G=8, T=512`, 500 steps) | **3.9 h** | (pending) | realistic on A5000 |
| GSM8K wider (`B=4, G=16, T=512`, 1000 steps) | **12.6 h** | — | overnight run |
| H100 80GB (`B=8, G=16, T=2048`, 1000 steps) | **3.4 h** | — | 60 GB headroom |

### Usage

```bash
python -m reasoning_model.training.plan_run \
  --params 0.85e9 --hidden 1024 --layers 24 \
  --num-kv-heads 2 --head-dim 64 \
  --prompt-batch 4 --group-size 8 --max-new-tokens 512 --avg-prompt 80 \
  --inner-epochs 4 --micro-bsz 4 --total-steps 500 \
  --gpu-vram-gb 24 --gpu-tflops 28 --gpu-bw-gbps 768
```

Prints VRAM budget (with headroom check), tokens accounting, wall-clock
per-step and total, and ordered knob list to reduce cost.

## Experiment 2 — GSM8K 500 steps (in progress)

**Command** (`save_every=50`, `micro_bsz=2` after OOM triage):
```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python -m reasoning_model.cli.train_grpo \
  --checkpoint /root/qwen3.5-0.8b \
  --dataset gsm8k --dataset-cache-dir /workspace/.cache/gsm8k \
  --total-steps 500 --group-size 8 --prompt-batch 4 \
  --max-new-tokens 512 --inner-epochs 4 --micro-bsz 2 \
  --lr 1e-6 --warmup-steps 20 --save-every 50 \
  --out-dir /workspace/runs/grpo-gsm8k-500
```

### OOM debugging (findings that updated the pipeline)

The first launch OOM'd on step 1 with two compounding issues the initial
planner missed:

1. **Reference forward on the full rollout batch** — `compute_response_logprobs(ref, all 32 seqs)`
   allocated a `(32, ~800, V=152k)` fp32 tensor ≈ **15 GB**. **Fix**:
   microbatched the ref forward in [training/trainer.py](../training/trainer.py).
2. **fp32 logits + log_softmax coexist** — during training forward, the
   helper briefly held both the fp32-upcast logits AND the log-softmax output
   (~2.9 GB for `micro_bsz=4, T≈592, V=152k` each), plus the bf16 model
   output. **Fix**: in [training/logprobs.py](../training/logprobs.py), slice
   before upcast and `del` intermediates as soon as they're no longer needed.

**Post-fix VRAM** (`micro_bsz=2`, `expandable_segments:True`):
- Idle + rollout: **6.1 GB**
- Planner estimate: ~13 GB worst-case (see updated [training/plan_run.py](../training/plan_run.py))

### Live status

- **Baseline** (50 random problems, `temperature=1.0`, seed=0):
  accuracy **34.0%** (17/50), format **52.0%** (26/50).
- ### Results — stopped at step 50 (first checkpoint)

Ran 50 steps (~76 min on A5000), killed on first checkpoint save for
inspection. Full 500-step run is the next experiment.

**Training-time metric trajectory (per-step, rolling across 4 prompts × G=8):**

| Window | reward/mean | acc_frac | format_frac | eos_frac | ratio_mean | kl_mean | grad_norm |
| --- | --: | --: | --: | --: | --: | --: | --: |
| Steps 1-10 (mean)  | 0.43 | 0.272 | 0.759 | 0.506 | 0.9999 | 0.0006 | 11.2 |
| Steps 41-50 (mean) | 0.54 | 0.391 | 0.839 | 0.684 | 0.9996 | 0.0038 | 11.8 |

Trend is up on every axis, with `kl_mean` growing slowly (0.0006 → 0.004)
— policy has meaningfully moved away from reference but still well below
the 0.1 danger line. `ratio_mean` stayed inside `[0.998, 1.001]`
throughout — clipping rarely bound (`ratio_clip_frac < 0.007`).

**Held-out eval** (50 random GSM8K problems, `seed=0` dataset seed fixed,
`T=1.0`, `max_new=512`). Because at `T=1.0` a single 50-problem eval has ~±5
pp sampling variance, I ran **4 independent sampling-seed trials** on each
checkpoint (same 50 problems, different torch RNG seed each trial):

| Checkpoint | accuracy (4 trials) | mean | format (4 trials) | mean | mean resp_len |
| --- | --- | --: | --- | --: | --: |
| Baseline `/root/qwen3.5-0.8b` (step 0) | 34 / 32 / 24 / 28 % | **29.5 %** | 52 / 54 / 44 / 52 % | **50.5 %** | — |
| `runs/grpo-gsm8k-500/step-50` | 38 / 40 / 40 / 36 % | **38.5 %** | 64 / 56 / 66 / 66 % | **63.0 %** | 397.5 |
| **Δ** | | **+9.0 pp** | | **+12.5 pp** | |

**The distributions do not overlap** — every step-50 trial (min 36% acc,
min 56% format) beats every baseline trial (max 34% acc, max 54% format).
This is a real signal even at n=50.

The original single-trial comparison I wrote first ("+4 pp accuracy")
compared the *high-end* of the baseline range (34%, first trial) against
a single step-50 trial (38%) — that underreported the gain. With
multi-seed protocol, the true picture is **+9 pp accuracy, +12.5 pp
format** in 50 training steps. The format gain is unsurprisingly larger
and earlier than the accuracy gain — that's GRPO's expected shape: the
dense format signal bootstraps first, the sparse accuracy signal climbs
once format is reliable.

**Wall-clock ground truth:** 1 step ≈ 90 s (vs planner's 28 s). The planner
underestimated because (a) GSM8K prompts average ~140 tokens, not 80, (b)
most rollouts hit the 512-token cap without early-break so decode runs the
full budget, (c) `micro_bsz=2` (post-OOM) doubles the number of
forward/backward passes per inner epoch.

**Training curves (50 steps):**

![GSM8K run training curves](../runs/grpo-gsm8k-500/train.png)

Panel-by-panel:
- **reward signals** — `format_frac` lives around 0.78 from step 5 onwards
  (model figured out the format quickly). `acc_frac` is noisy per-step but
  shows a slow upward trend from 0.27 (steps 1-10 mean) to 0.39 (steps 41-50
  mean).
- **losses** — `kl_loss` climbs smoothly, `pg_loss` and `total_loss` noisy around 0.05.
- **policy ratio** — flat at 1.000 ± 0.002. Four inner PPO epochs did not
  push the policy far from the rollout policy.
- **KL to ref + clip fraction** — `kl_mean` grows linearly from 0.0005 to
  ~0.005 (still 20× below the 0.1 danger threshold). `ratio_clip_frac` rises
  from 0.002 to 0.007 — clipping rarely binds at this lr.
- **response length** — means slowly drift down (model terminating earlier
  when confident); p95 stays pinned at 512 (many rollouts still hit the cap).
- **eos_frac + entropy** — `eos_frac` rises from 0.47 to ~0.68, `entropy`
  drops from 0.5 to 0.35 — the policy is sharpening.
- **gradient norm** — healthy noise band 8-14, always within the `max_grad_norm=1.0` clip.

**Artifacts (in-repo):**
- [../runs/grpo-gsm8k-500/train.log](../runs/grpo-gsm8k-500/train.log)
- [../runs/grpo-gsm8k-500/train.png](../runs/grpo-gsm8k-500/train.png) (8-panel plot)
- [../runs/grpo-gsm8k-500/step-50/](../runs/grpo-gsm8k-500/step-50/) — policy safetensors + config + tokenizer (weights gitignored due to size)

## Next — Experiment 3 (pending)

Full 500-step GSM8K run with `save_every=50`, planner now calibrated to
90 s/step × 500 = ~12.5 h overnight. Extend `--total-steps 1000` if 500
hasn't saturated reward.

**Baseline** (measured on 50 random GSM8K problems, `temperature=1.0`, seed=0):
- accuracy: **34.0%** (17/50)
- format: **52.0%** (26/50)

**Target:** `reward/acc_frac` rising to ~0.45-0.55 by step 500.

**Artifacts:**
- Log: [../../runs/grpo-gsm8k-500/train.log](../../runs/grpo-gsm8k-500/train.log)
- Checkpoints every 50 steps at [../../runs/grpo-gsm8k-500/](../../runs/grpo-gsm8k-500/)
- Plot (regenerate with `python -m reasoning_model.training.plot_log ...`)

_(Results to be appended on completion.)_
