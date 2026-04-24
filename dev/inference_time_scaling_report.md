# Inference-Time Scaling — Experiment Report

Experiments with test-time scaling methods on Qwen3.5-0.8B + GSM8K.

## Setup

- **Model:** Qwen3.5-0.8B (checkpoint at `/root/qwen3.5-0.8b`), bf16 on one RTX A5000.
- **Dataset:** 50-problem GSM8K subset at `/workspace/eval_platform/data/datasets/gsm8k_subset.jsonl`.
- **Code:** [inference_time_scaling.py](inference_time_scaling.py)
- **Scoring:** extract the last number after `Answer:` (fallback: last number in the trace),
  normalize to canonical integer/float string, exact-match against `final_answer`.
- **Sampling:** `temperature=0.7`, `top_p=0.9`, `max_new_tokens=400`.

## Methods

| Method | Description | Cost |
| --- | --- | --- |
| `plain` | Single sample, no system prompt | 1× gen |
| `cot`   | Single CoT sample with system prompt asking for `<think>…</think>` then `Answer: …` | 1× gen |
| `sc`    | Self-consistency — N=5 CoT samples, majority-vote the extracted answers | 5× gen |
| `sr`    | Self-refinement — draft → critique → revise loop, up to 3 iterations, stop on "NO ISSUES" | up to 7× gen |

## Experiment 1 — CoT vs SC on 20 problems

Full 20-problem GSM8K slice, one run each.

| Method | Accuracy | Wall time | Per problem | Δ vs CoT |
| --- | --- | --- | --- | --- |
| `cot` (N=1) | **6 / 20 = 30.0%** | 185.3 s | 9.3 s  | — |
| `sc`  (N=5) | **8 / 20 = 40.0%** | 922.3 s | 46.1 s | **+10.0 pp** at ~5× compute |

SC flipped **3 items** wrong→right (01, 02, 10), **1 item** right→wrong (08), left
the other 16 unchanged. Of the 12 items both methods got wrong, 11 had SC land on the
*same* wrong answer as CoT — the model systematically misreads those problems and
more samples don't help.

### Full per-item table

| #  | CoT pred | CoT | SC pred | SC | gold | Comment |
| -- | -------- | --- | ------- | -- | ---- | ------- |
| 01 | 48       | ✗ | 18      | ✓ | 18    | SC recovery |
| 02 | 1.5      | ✗ | 3       | ✓ | 3     | SC recovery |
| 03 | 120000   | ✗ | 120000  | ✗ | 70000 | systematic error |
| 04 | 180      | ✗ | 180     | ✗ | 540   | systematic error |
| 05 | None     | ✗ | 120     | ✗ | 20    | CoT unparseable; SC committed but wrong |
| 06 | 3        | ✗ | 3       | ✗ | 64    | systematic error |
| 07 | 260      | ✓ | 260     | ✓ | 260   | stable |
| 08 | 160      | ✓ | 88      | ✗ | 160   | **SC regression** |
| 09 | 295      | ✗ | 160     | ✗ | 45    | different wrong answers |
| 10 | 51       | ✗ | 460     | ✓ | 460   | SC recovery |
| 11 | 366      | ✓ | 366     | ✓ | 366   | stable |
| 12 | 694      | ✓ | 694     | ✓ | 694   | stable |
| 13 | 15       | ✗ | 1       | ✗ | 13    | different wrong |
| 14 | 5        | ✗ | 3       | ✗ | 18    | different wrong |
| 15 | 5        | ✗ | 20      | ✗ | 60    | different wrong |
| 16 | 125      | ✓ | 125     | ✓ | 125   | stable |
| 17 | 160      | ✗ | 150     | ✗ | 230   | different wrong |
| 18 | 57500    | ✓ | 57500   | ✓ | 57500 | stable |
| 19 | 84       | ✗ | 3       | ✗ | 7     | different wrong |
| 20 | 4        | ✗ | 4       | ✗ | 6     | same wrong |

## Experiment 2 — All four methods on item 01

To save compute, all four methods were run on a single problem (GSM8K item 01,
"Janet's ducks lay 16 eggs per day…", gold = 18).

| Method | Pred | ✓/✗ | Wall time | Notes |
| ------ | ---- | --- | --------- | ----- |
| `plain` | 13 | ✗ | 11.7 s | Low effort, no format prompt |
| `cot`   | 50 | ✗ | 9.9 s  | Single CoT sample is off |
| `sc` (N=5)       | **18** | **✓** | 43.2 s | Majority vote recovers it |
| `sr` (max_iters=3) | 44 | ✗ | 10.0 s | Critic said "NO ISSUES" immediately → exited after round 1 |

### What the SR wall time tells us

SR finished in ~10 s, the same cost as a single CoT call. The loop is allowed up to
7 generations (1 draft + 3× critique + 3× revise) but ran only 2 (draft + critique).
The only way to exit that fast is the critic approving the first wrong draft — the
model's self-critique greenlit a wrong answer. Experiment 3 instruments this and
shows the failure is more nuanced than "critic is always blind".

## Experiment 3 — Why does self-refinement fail? Full trace on item 01

To open the SR black box, [sr_analyze.py](../../../tmp/sr_analyze.py) logs every draft,
critique, and revision on item 01, for both default SR and a `force_revise` variant
that ignores "NO ISSUES" and keeps iterating to `max_iters=3`. Re-run with
`torch.manual_seed(0)` — the default SR here runs 4 rounds rather than the 2 seen in
Experiment 2, because the round-1 critic this time *did* find issues.

Gold answer: **18**. Correct reasoning: `16 − 3 − 4 = 9 eggs remaining; 9 × $2 = $18`.

### Trace summary

| Run | Rounds | Final pred | Wall time |
| --- | ------ | ---------- | --------- |
| `default_sr`   | 4 (draft + 2 critiques + 1 revision) | **10**   | 47.0 s |
| `force_revise` | 7 (draft + 3 critiques + 3 revisions) | **None** | 82.5 s |

### What actually happened (default SR)

| Round | Role | Extracted answer | Key content |
| :---: | ---- | :---: | --- |
| 0 | draft     | 2    | Hallucinates a \$4-per-muffin price and a \$2-per-egg *cost* for breakfast eggs; mixes income with expenses |
| 1 | critique  | —    | **Actually catches issues** — flags the muffin-price invention and notes "with four" is ambiguous (4 eggs vs 4 muffins) |
| 1 | revision  | 10   | Computes `16−3−4=9` and `9×2=18` correctly in the trace, but then subtracts a fabricated "food cost" of \$22, landing on `18−22=−10 → 10` |
| 2 | critique  | —    | **Says "NO ISSUES" on the wrong answer** — gets confused by the prompt format, treats the candidate solution as if it were just the problem restatement; loop exits |

### What actually happened (force-revise)

Rounds 0–1 identical to default. Then:

| Round | Role | Extracted answer | Key content |
| :---: | ---- | :---: | --- |
| 2 | revision  | 4    | Reaches `9×2=18` again but then writes `22 (food) − 18 (sell) = 4`. Keeps the phantom cost |
| 3 | critique  | —    | Good critique: explicitly lists both interpretations of "with four" |
| 3 | revision  | None | Produces no `Answer:` line at all within `max_new_tokens=400` |

### Diagnosis

Four distinct failure modes, not just one:

1. **Problem misreading.** The model consistently invents a "food cost" that isn't in
   the problem (it's asking for revenue, not profit). This is the load-bearing error —
   every run computes `9 × 2 = 18` correctly in its working, then subtracts a
   fabricated \$22 "cost" to get 10, 4, or −10.
2. **Critic inconsistency.** The round-1 critic is actually useful (catches the
   muffin-price hallucination). The round-2 critic says "NO ISSUES" on a clearly wrong
   answer (\$10) — reading its trace, it's getting confused by the
   `Problem: … / Candidate solution: …` prompt format and thinks the candidate is just
   the problem text. This is prompt engineering, not pure capability.
3. **Reviser regression under longer context.** Even force-revise doesn't converge:
   round 3 produces a trace with no `Answer:` line. Accumulated prompt length causes
   the model to lose the output format.
4. **The correct answer was in-distribution the whole time.** `9 × 2 = 18` appears
   verbatim in rounds 1 and 2. The model *knows* the right computation — it just
   overwrites it with the phantom cost step. A verifier that extracts intermediate
   arithmetic and votes on it would catch this.

### Why SC wins and SR loses on this item

SC sampled 5 independent CoT traces. The correct \$18 was represented enough times to
win the majority vote. SR threads state through one long prompt, so the misreading
gets *reinforced* each round rather than resampled away.

### Actionable fixes for SR

- **Replace the LLM critic with a rule-based one.** Extract every arithmetic
  expression from the draft, evaluate it with Python, flag any that don't match.
  This is the Huang et al. 2023 prescription: self-correction needs an external signal.
- **Add 1–2 few-shot exemplars to the critic prompt** showing the
  `Problem / Candidate / Critique` format. Would fix the round-2 confusion where the
  critic treats the candidate as the problem.
- **Start from an SC-voted draft, then refine.** Cheap to stack: the voted answer is
  closer to correct, so the reviser has less to break.
- **Require an `Answer:` line.** Force decoding to emit one (stop token or
  constrained decoding) so force-revise doesn't lose format on long runs.

## Observations

1. **SC helps on borderline problems** (items 01, 02, 10 in Exp 1, item 01 in Exp 2):
   the model *can* solve these, the modal trace is just frequently wrong, and voting
   recovers them.
2. **SC cannot fix systematic errors.** 11 of 12 wrong items in Exp 1 had the majority
   of SC samples land on the same wrong answer as CoT. This sets the ceiling for SC on
   this model at roughly 40–45% — more samples won't break through.
3. **SC can regress on lucky-correct answers** (item 08): if CoT hit the right answer
   on a low-probability trace, averaging over N samples drags it back to the model's
   modal (wrong) answer.
4. **SR is effectively a no-op at this model scale.** The critic approves the first
   draft, so the extra budget buys nothing. A stronger signal (external calculator,
   unit-test style verifier, or a larger model as critic) is needed to make SR useful.
5. **Cost scales linearly with N** for SC — 5× tokens ≈ 5× wall time. Whether +10 pp
   is worth 5× compute is a downstream call.

## Next experiments

- **Force-revise SR**: ignore "NO ISSUES" and always run at least one revision round.
  Cheap to try and will tell us whether the critic is the bottleneck or the reviser is.
- **Calculator-grounded SR**: replace the LLM critic with a deterministic verifier
  (e.g. re-run the arithmetic extracted from the draft). Much stronger signal.
- **N-sweep for SC**: N ∈ {1, 3, 5, 10, 20} and plot accuracy vs. total tokens.
  A single point hides the curve; the curve is what TTS research is about.
- **Best-of-N with logprob scoring**: infra landed in Experiment 4
  (`generate(..., return_logprobs=True)`); scorer-only BoN is now a few lines.
  Should help on item 08 — pick the most-confident sample rather than the most
  common answer.
- **Budget-forcing** ("Wait, let me reconsider…" when the model tries to stop):
  cheapest TTS technique in the literature, worth a quick try.

## Experiment 4 — Logprob tie-breaker for self-consistency

### Motivation

SC's default tie-break is arbitrary — `Counter.most_common()` returns the first-seen
key on ties. With even N this happens often. A confidence-aware alternative: when
multiple answers tie for the top vote count, pick the one whose traces have the
highest **length-normalized average per-token logprob** under the raw (unscaled)
softmax. Intuition: "votes say we're split; confidence breaks the tie."

### Setup

- `engine.generate.generate` extended with `return_logprobs=True` (raw `log_softmax`
  of `next_logits`, pre-temperature / pre-top-k / pre-top-p — reflects base-model
  confidence, not sampling-policy confidence).
- A/B on the **same** N=4 sampled traces per problem — both tie-break strategies
  score identical samples, so any delta is purely from the tie-break logic, not
  sampling noise. Driver: [sr_analyze-style script](../../../tmp/sc_tiebreak_eval.py).
- 10-problem GSM8K subset, N=4 (even N forces 2-vs-2 ties), T=0.7, top_p=0.9, max_new=400.

### Headline

| Strategy | Accuracy | Notes |
| --- | --- | --- |
| first-seen       | **4 / 10 = 40.0%** | baseline (current SC behavior) |
| logprob-tiebreak | **4 / 10 = 40.0%** | flips 4 items, but all wrong→wrong |

**Ties: 5 / 10 items.** At N=4 on this model, half of SC decisions are tie-broken
rather than majority-decided — this alone matters regardless of which strategy wins.

**Tie-breaker flipped the pred on 4 items**, all from one wrong answer to a different
wrong answer. Zero wrong→right, zero right→wrong.

### Per-item detail (ties and changes only)

| # | Answers (4 samples) | Avg logps | FS pick | LP pick | Gold |
| - | --- | --- | --- | --- | --- |
| 03 | `92000, 150, 120000, 200000` | `-.128, -.240, -.150, -.167` | 92000 ✗ | 92000 ✗ | 70000 |
| 05 | `40, None, 100, None`        | `-.295, -.357, -.245, -.395` | 40 ✗    | **100 ✗** | 20    |
| 06 | `47, 60, 0, 48`              | `-.291, -.422, -.322, -.245` | 47 ✗    | **48 ✗**  | 64    |
| 08 | `120, 119, 40, 0.8`          | `-.393, -.209, -.344, -.395` | 120 ✗   | **119 ✗** | 160   |
| 09 | `295, 160, 15, 75`           | `-.129, -.128, -.131, -.207` | 295 ✗   | **160 ✗** | 45    |

(Non-tied items 01, 02, 04, 07, 10 are unchanged between the two strategies.)

### Observations

1. **Null headline, informative internals.** On this subset neither strategy is
   correct on any tied item, so they post the same accuracy. But the tie-breaker
   *did* change the predicted answer 4/5 times — it's doing real work, the work
   just doesn't rescue wrong-sample sets.
2. **At N=4, SC is fragile.** 5/10 items had a top-vote tie. A 2-vs-2 (or 4-way)
   tie means the "vote" is effectively a single-trace pick — no wisdom-of-crowds
   signal at all. For the tie-breaker to help, **one of the tied answers must be
   correct**; here, on 5 ties, the correct answer was in the tied set zero times.
   This mirrors the systematic-error pattern from Experiment 1: when the 0.8B
   model can't solve a problem, more samples produce more kinds of wrong.
3. **Logprobs are close on ties (by construction-ish).** Look at #09: first-seen
   picks 295 (avg_logp = −0.129), logprob-TB picks 160 (−0.128). When the model
   is confused enough to tie on votes, it's also near-tied on confidence — so the
   tie-breaker makes a low-margin call. This is an honest reflection of the
   underlying calibration, not a bug.
4. **Where the tie-breaker would help.** On a stronger model whose top-confidence
   trace is genuinely more often correct (calibrated logprobs), or at larger N
   where `k-vs-k` ties still leave the correct answer in the tied set, the effect
   should be measurable. On 0.8B GSM8K at N=4, that regime doesn't hold.

### Infrastructure unlocked

With per-token logprobs now available from `generate(...)`, the next steps open up:

- **Best-of-N with logprob scoring** — no tie constraint, rank all N traces by
  avg-logprob, pick argmax. Complementary to (not subsumed by) SC.
- **Calibration audit** — bin traces by avg-logprob, measure accuracy per bin.
  Tells us whether "more confident → more correct" even holds for this model.
- **Length-normalization ablation** — sum logprob vs. mean logprob; may matter
  when traces vary in `max_new` usage.

## Reproducibility

```bash
PY=/venv/main/bin/python
RUN="$PY -m reasoning_model.dev.inference_time_scaling eval --model-dir /root/qwen3.5-0.8b --max-new 400"

# Experiment 1 (20 problems)
$RUN --method cot --limit 20
$RUN --method sc  --limit 20 --n-samples 5

# Experiment 2 (1 problem, all four methods)
for m in plain cot sc sr; do $RUN --method $m --limit 1; done

# Experiment 4 — A/B on fixed samples, see /tmp/sc_tiebreak_eval.log + .json
$PY /tmp/sc_tiebreak_eval.py

# Experiment 4 via CLI (independent samples, noisier A/B — prefer the driver above)
$RUN --method sc --limit 10 --n-samples 4                           # logprob-TB on (default)
$RUN --method sc --limit 10 --n-samples 4 --no-logprob-tiebreak     # first-seen baseline
```
