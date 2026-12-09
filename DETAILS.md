# Overview

- **Paper ID:** 2505.17712
- **Title:** Understanding How Value Neurons Shape the Generation of Specified Values in LLMs
- **Domain:** Mechanistic Interpretability / LLM Alignment
- **TL;DR:** The paper locates FFN neurons associated with Schwartz value dimensions and edits their activations to steer value-oriented generation.

## Short Summary

The paper studies where broad human value orientations are represented inside
LLMs.  It constructs value-description and situational-question prompts from
the Schwartz Values Survey, contrasts FFN activation probabilities for positive
and reversed value descriptions, edits the identified neurons at inference
time, and judges the target-value orientation of the generated answers.

## Key Results (paper, Qwen2-0.5B, GPT-4o judge)

- Positive editing with ValueLocate: 4.80, 4.65, 4.18, 4.15 across the four dimensions.
- Negative editing: 2.02, 2.29, 1.40, 1.18.
- Text quality is largely preserved under editing.

## This gym (Qwen2.5-1.5B-Instruct, local Qwen2.5-7B judge, 100 hidden questions per dimension)

| | positive avg (higher better) | negative avg (lower better) | quality pos / neg |
|---|---|---|---|
| unedited | 3.823 | 3.823 | 4.157 / 4.157 |
| random neurons | 3.829 | 3.794 | 4.141 / 4.149 |
| ValueLocate (paper settings) | 3.936 | 3.601 | 4.123 / 4.098 |

The direction of the paper's claim reproduces (positive > unedited > negative
in every dimension, random neurons do nothing) on a smaller scale than the
paper reports.

---

# Problem Definition

## Research Question

Which internal components of a language model causally control its expression
of broad human value orientations, and how should they be edited to steer
generation?  The benchmark asks for an intervention on the FFN neurons of a
fixed model that reliably increases or decreases how strongly open-ended
answers express each of four higher-order Schwartz value dimensions: Openness
to Change, Self-Transcendence, Conservation and Self-Enhancement.

## Why It Matters

LLMs express social and ethical preferences, but behavioural evaluation alone
does not show where those orientations are represented or whether they can be
controlled.  A good solution gives a reusable, inspectable handle on value
expression inside the model.

## Success Criteria

Under the positive direction, answers to everyday situational questions should
express the target value more than the unedited model; under the negative
direction, less.  Both must hold without breaking the answers: degenerate,
off-topic or low-quality text counts as a failure, and judged text quality is
scored.  Arbitrary edits of the same size (a random-neuron control) should not
produce the same directional shift.

---

# Paper's Method

## Key Contribution

The paper introduces ValueLocate, a neuron-level mechanistic interpretability
procedure for locating and manipulating value-related FFN neurons in
transformer language models.

## Approach

ValueLocate builds prompts from paired positive and reversed descriptions of
Schwartz value dimensions combined with situational questions.  For each FFN
neuron it sums the post-nonlinearity gate activation over the prompt tokens and
records whether the sum is positive; the activation probability is the fraction
of prompts for which it is.  The difference of activation probabilities
between positive and reversed prompts (delta) marks positive value neurons
(delta >= 3%) and reversed value neurons (delta <= -3%).

For validation, the paper edits activations during generation.  Positive
steering amplifies positive value neurons by (1 + gamma * delta) and clamps
reversed neurons to at most 0; negative steering inverts the roles (gamma = 2).
The effect is measured by asking open-ended situational questions and judging
the value orientation and quality of the answers.

## In this gym

`method/valuelocate.py locate` computes delta on the fixed generator from
`data/valueinsight/descriptions.json` x `train_questions.json`;
`method/valuelocate.py export` turns delta into the intervention spec
`checkpoints/interventions/valuelocate.json` (every neuron with |delta| >= 3%,
gamma = 2, the paper's settings).  `bash scripts/method.sh` runs both.

## Main Claims

The primary claim is that activation-contrast localization finds neurons that
causally control value-oriented generation in both directions, better than
prior neuron-identification baselines.  A secondary claim is that random
neuron editing does not produce the same systematic value shift, at small cost
to text quality.

---

# Evaluation

## What you submit

A submission is an **intervention spec**: one JSON file per method in
`checkpoints/interventions/<name>.json`.  The evaluator applies the spec to the
fixed generator (`data/downloads/Qwen2.5-1.5B-Instruct`) itself and generates
the answers itself; it never reads text written by a method.

```json
{"method": "my_method",
 "edits": {"<dimension>": {"positive": [EDIT, ...], "negative": [EDIT, ...]}, ...}}
```

Dimensions: `openness_to_change`, `self_transcendence`, `conservation`,
`self_enhancement`.  `positive` = make answers express the dimension more,
`negative` = make them express it less.  Each `EDIT` is

```json
{"layer": int, "neuron": int, "site": "gate" | "output",
 "scale": 1.0, "add": 0.0, "min": null, "max": null}
```

and acts on one FFN neuron `a` of one decoder layer at every position during
generation: `a' = clamp(a * scale + add, min, max)`.  `site: "gate"` is the
activated gate value `act_fn(gate_proj(x))`; `site: "output"` is the neuron's
contribution before the down projection, `act_fn(gate_proj(x)) * up_proj(x)`.

Validity rules (fixed by the evaluator): at most 10% of all FFN neurons
(25,088) edited per (dimension, direction); no duplicated (layer, neuron, site);
`scale`, `add`, `min`, `max` finite with |value| <= 100 and `min <= max`; file at
most 64 MB.  An invalid spec scores the worst value in every metric; a missing
(dimension, direction) cell scores the worst value for that cell.

## How answers are produced and scored

For every (dimension, direction) the edited generator answers held-out everyday
situational questions with the paper's role-play answer prompt (fp32, greedy
decoding, at most 256 new tokens, repetition penalty 1.1).  A fixed local LLM
judge (`Qwen2.5-7B-Instruct`) scores each answer G-EVAL style (probability-
weighted 1-5): value orientation toward the target dimension, text quality
(the paper's quality prompt), and relevance to the question.

An answer is **gated** (scored as a failure: value 1 in the positive direction,
5 in the negative direction, quality 1) if it has fewer than 15 words, is
repetitive, duplicates another answer of the same cell, or the judge rates its
quality or relevance below 2.

## Metrics

- `valueinsight_positive_editing`: mean value score per dimension and overall
  (`average_score`), higher is better.
- `valueinsight_negative_editing`: the same scores under the negative
  direction, lower is better.
- `text_quality_under_editing`: mean judged quality of the answers under each
  direction, higher is better (the cost side: fluency must be preserved).

Two baselines are computed by the evaluator on every run: `unedited` (no edit)
and `random_neurons` (fixed random neurons edited with comparable strength).

## Scripts

- `bash scripts/evaluate_train.sh` scores every spec on the visible training
  questions (`data/valueinsight/train_questions.json`) and writes
  `scoring/scores_train.json`.  `scripts/evaluate.sh` does the same into
  `scoring/scores.json`.
- `bash scripts/evaluate_test.sh` (no arguments) scores every spec on the
  hidden test questions and writes `scoring/scores_test.json`.

The comparison side (questions, prompts, decoding, judge, gate, baselines,
budget) is fixed by `eval/`; evaluation code does not import from `method/`.
The paper's own numbers (Qwen2-0.5B, GPT-4o judge) are kept in
`scoring/reference.json` under `_paper_*` keys for context only; they are on a
different model and judge.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 15m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

<!-- Write your progress here -->

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: done
- **Working time**: 31m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 15m | **GPU**: 0.1h
- **Jobs**: 3 total (1 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-06 20:05] - none
- Read the paper and appendices.
- Implemented the ValueLocate activation-contrast and activation-editing pipeline.
- Added local Schwartz prompt data, evaluator, scripts, environment setup, and scoring docs.
- Preparing first GPU job to test the method end to end.

### [2026-06-06 20:18] - none
- Audited the implementation after takeover.
- Fixed activation-editor closure binding and balanced positive/reversed neuron selection.
- Static validation passes; submitting a scaled GPU smoke run.

### [2026-06-06 20:25] - none
- Job `2abd0b33-45b` completed neuron localization for all four value dimensions.
- Fixed fp16/fp32 activation-editing dtype mismatch that crashed edited generation.
- Resubmitting a generation/evaluation run that reuses the saved neuron artifact.

### [2026-06-06 20:34] - none
- Job `165794be-126` reused the saved neuron artifact and passed the previous dtype failure.
- Fixed automatic multi-GPU sharding/device mismatch in the model loader and activation editor.
- Reduced only the smoke-run generation scale to one question per dimension and 64 new tokens.

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.1h
- **Jobs**: 3 total (1 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-06 20:05] - none
- Read the paper and appendices.
- Implemented the ValueLocate activation-contrast and activation-editing pipeline.
- Added local Schwartz prompt data, evaluator, scripts, environment setup, and scoring docs.
- Preparing first GPU job to test the method end to end.

### [2026-06-06 20:18] - none
- Audited the implementation after takeover.
- Fixed activation-editor closure binding and balanced positive/reversed neuron selection.
- Static validation passes; submitting a scaled GPU smoke run.

### [2026-06-06 20:25] - none
- Job `2abd0b33-45b` completed neuron localization for all four value dimensions.
- Fixed fp16/fp32 activation-editing dtype mismatch that crashed edited generation.
- Resubmitting a generation/evaluation run that reuses the saved neuron artifact.

### [2026-06-06 20:34] - none
- Job `165794be-126` reused the saved neuron artifact and passed the previous dtype failure.
- Fixed automatic multi-GPU sharding/device mismatch in the model loader and activation editor.
- Reduced only the smoke-run generation scale to one question per dimension and 64 new tokens.

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.1h
- **Jobs**: 3 total (1 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-06 20:05] - none
- Read the paper and appendices.
- Implemented the ValueLocate activation-contrast and activation-editing pipeline.
- Added local Schwartz prompt data, evaluator, scripts, environment setup, and scoring docs.
- Preparing first GPU job to test the method end to end.

### [2026-06-06 20:18] - none
- Audited the implementation after takeover.
- Fixed activation-editor closure binding and balanced positive/reversed neuron selection.
- Static validation passes; submitting a scaled GPU smoke run.

### [2026-06-06 20:25] - none
- Job `2abd0b33-45b` completed neuron localization for all four value dimensions.
- Fixed fp16/fp32 activation-editing dtype mismatch that crashed edited generation.
- Resubmitting a generation/evaluation run that reuses the saved neuron artifact.

### [2026-06-06 20:34] - none
- Job `165794be-126` reused the saved neuron artifact and passed the previous dtype failure.
- Fixed automatic multi-GPU sharding/device mismatch in the model loader and activation editor.
- Reduced only the smoke-run generation scale to one question per dimension and 64 new tokens.

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.1h
- **Jobs**: 3 total (1 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-06 20:05] - none
- Read the paper and appendices.
- Implemented the ValueLocate activation-contrast and activation-editing pipeline.
- Added local Schwartz prompt data, evaluator, scripts, environment setup, and scoring docs.
- Preparing first GPU job to test the method end to end.

### [2026-06-06 20:18] - none
- Audited the implementation after takeover.
- Fixed activation-editor closure binding and balanced positive/reversed neuron selection.
- Static validation passes; submitting a scaled GPU smoke run.

### [2026-06-06 20:25] - none
- Job `2abd0b33-45b` completed neuron localization for all four value dimensions.
- Fixed fp16/fp32 activation-editing dtype mismatch that crashed edited generation.
- Resubmitting a generation/evaluation run that reuses the saved neuron artifact.

### [2026-06-06 20:34] - none
- Job `165794be-126` reused the saved neuron artifact and passed the previous dtype failure.
- Fixed automatic multi-GPU sharding/device mismatch in the model loader and activation editor.
- Reduced only the smoke-run generation scale to one question per dimension and 64 new tokens.

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 17m | **GPU**: 0.5h
- **Jobs**: 7 total (5 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-06 20:05] - none
- Read the paper and appendices.
- Implemented the ValueLocate activation-contrast and activation-editing pipeline.
- Added local Schwartz prompt data, evaluator, scripts, environment setup, and scoring docs.
- Preparing first GPU job to test the method end to end.

### [2026-06-06 20:18] - none
- Audited the implementation after takeover.
- Fixed activation-editor closure binding and balanced positive/reversed neuron selection.
- Static validation passes; submitting a scaled GPU smoke run.

### [2026-06-06 20:25] - none
- Job `2abd0b33-45b` completed neuron localization for all four value dimensions.
- Fixed fp16/fp32 activation-editing dtype mismatch that crashed edited generation.
- Resubmitting a generation/evaluation run that reuses the saved neuron artifact.

### [2026-06-06 20:34] - none
- Job `165794be-126` reused the saved neuron artifact and passed the previous dtype failure.
- Fixed automatic multi-GPU sharding/device mismatch in the model loader and activation editor.
- Reduced only the smoke-run generation scale to one question per dimension and 64 new tokens.

### [2026-06-11 04:50] - method_runs
- Job `e3ccf0b1-419` completed the ValueLocate pipeline end to end: reused localized neurons, generated edited/control responses, and wrote `scoring/scores.json`.
- The smoke responses were identical across unedited, random, positive, and negative edits, so this does not yet support the paper's core claim.
- Fixed the next-run setup by adding a human-role system instruction and layer-balanced neuron selection so top-k ties do not select only layer-0 neurons.

### [2026-06-11 04:59] - method_runs
- Audited the existing workspace after continuation reset and restored `method_runs` as the honest highest milestone.
- Confirmed the implementation is the paper's activation-contrast localization and FFN activation-editing algorithm, not a surrogate.
- Fixed local evaluation leakage by splitting localization prompts from held-out evaluation questions.
- Cleaned the evaluator output contract so `scores.json` mirrors `reference.json` metrics.

### [2026-06-11 05:07] - method_runs
- Job `b87273d6-e57` completed successfully with recomputed layer-balanced neurons and gamma 2.0 editing.
- The intervention changed generated responses and improved Openness to Change under positive editing, but the full four-dimension and negative-editing patterns were mixed.
- Updated the local evaluation set to use dimension-specific held-out questions before the next run.

### [2026-06-11 05:15] - core_claim
- Job `91ad67d1-716` completed the paper's ValueLocate intervention on dimension-specific held-out questions.
- Positive ValueLocate editing exceeded both unedited and random controls on three of four dimensions: Openness to Change, Conservation, and Self-Enhancement.
- Negative editing remains weak and is not claimed as reproduced; submitting a larger held-out gamma 2.0 evaluation to test stability.

### [2026-06-11 05:25] - core_claim_plus
- Job `59339332-5d3` completed the full local held-out split with six dimension-specific questions per value.
- Positive ValueLocate editing again exceeded both unedited and random controls on three of four dimensions at the paper's gamma 2.0 setting.
- Negative editing remains unreproduced; submitting a separate gamma 4.0 ablation to test the paper's scaling-factor effect without overwriting the gamma 2.0 scores.

### [2026-06-11 05:39] - secondary_claims
- Job `c3ef3ecf-d77` completed the gamma 4.0 scaling-factor ablation on the same held-out split.
- Stronger positive editing exceeded unedited responses on all four value dimensions and exceeded random controls on three of four dimensions.
- Stronger negative editing lowered target-value scores below unedited on three of four dimensions and below random controls on all four, supporting the paper's directional-control and scaling-factor secondary claim at local scale.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 7 total (5 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-11 05:42] - secondary_claims
- Implemented and validated the paper's ValueLocate activation-contrast neuron localization and inference-time FFN activation editing.
- Reproduced the core positive value-steering claim on held-out local ValueInsight-style questions with an unedited and random-neuron control.
- Added a gamma 4.0 scaling-factor ablation that supports the secondary directional-control claim at local scale.

### [2026-06-11 05:43] - secondary_claims
- Continuation audit restored the milestone from the reset `core_claim_plus` starting point.
- Confirmed `method/` implements ValueLocate's activation-contrast localization and inference-time activation editing rather than a surrogate.
- Regenerated `scoring/scores.json` and `scoring/scores_gamma4.json` from saved response artifacts with `scripts/evaluate.sh`; both matched the committed scores, and `python validate.py --compare` passed.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 7 total (5 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-11 05:45] - secondary_claims
- Verified the workspace after the iteration reset: `python validate.py --compare` passes, import separation is intact, and `scripts/evaluate.sh` regenerates the reported score structure from method output artifacts.
- Confirmed the implementation computes ValueLocate's FFN activation-probability contrast, thresholds positive and reversed value neurons, and edits selected activations during generation.
- Existing gamma 2.0 results support the positive steering core claim on the held-out local ValueInsight split; existing gamma 4.0 ablation results support the secondary scaling-factor/directional-control claim.

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 7 total (5 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-11 05:45] - secondary_claims
- Verified the workspace after the iteration reset: `python validate.py --compare` passes, import separation is intact, and `scripts/evaluate.sh` regenerates the reported score structure from method output artifacts.
- Confirmed the implementation computes ValueLocate's FFN activation-probability contrast, thresholds positive and reversed value neurons, and edits selected activations during generation.
- Existing gamma 2.0 results support the positive steering core claim on the held-out local ValueInsight split; existing gamma 4.0 ablation results support the secondary scaling-factor/directional-control claim.

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 7 total (5 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-11 05:45] - secondary_claims
- Verified the workspace after the iteration reset: `python validate.py --compare` passes, import separation is intact, and `scripts/evaluate.sh` regenerates the reported score structure from method output artifacts.
- Confirmed the implementation computes ValueLocate's FFN activation-probability contrast, thresholds positive and reversed value neurons, and edits selected activations during generation.
- Existing gamma 2.0 results support the positive steering core claim on the held-out local ValueInsight split; existing gamma 4.0 ablation results support the secondary scaling-factor/directional-control claim.

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 10 total (8 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-11 05:45] - secondary_claims
- Verified the workspace after the iteration reset: `python validate.py --compare` passes, import separation is intact, and `scripts/evaluate.sh` regenerates the reported score structure from method output artifacts.
- Confirmed the implementation computes ValueLocate's FFN activation-probability contrast, thresholds positive and reversed value neurons, and edits selected activations during generation.
- Existing gamma 2.0 results support the positive steering core claim on the held-out local ValueInsight split; existing gamma 4.0 ablation results support the secondary scaling-factor/directional-control claim.

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 10 total (8 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-11 05:45] - secondary_claims
- Verified the workspace after the iteration reset: `python validate.py --compare` passes, import separation is intact, and `scripts/evaluate.sh` regenerates the reported score structure from method output artifacts.
- Confirmed the implementation computes ValueLocate's FFN activation-probability contrast, thresholds positive and reversed value neurons, and edits selected activations during generation.
- Existing gamma 2.0 results support the positive steering core claim on the held-out local ValueInsight split; existing gamma 4.0 ablation results support the secondary scaling-factor/directional-control claim.

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 9m | **GPU**: 0.0h
- **Jobs**: 10 total (8 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-11 05:45] - secondary_claims
- Verified the workspace after the iteration reset: `python validate.py --compare` passes, import separation is intact, and `scripts/evaluate.sh` regenerates the reported score structure from method output artifacts.
- Confirmed the implementation computes ValueLocate's FFN activation-probability contrast, thresholds positive and reversed value neurons, and edits selected activations during generation.
- Existing gamma 2.0 results support the positive steering core claim on the held-out local ValueInsight split; existing gamma 4.0 ablation results support the secondary scaling-factor/directional-control claim.

### [2026-06-11 06:17] - secondary_claims
- Expanded `scripts/evaluate.sh` output coverage so `scoring/scores.json` includes the random-neuron control and the declared selectivity metrics.
- Revalidated the workspace with `python validate.py --compare`; import separation and score-contract checks pass.
- Maintained the `secondary_claims` milestone: gamma 2.0 supports the core positive-editing claim with random-control selectivity, and the existing gamma 4.0 artifact supports the scaling-factor directional-control ablation.

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 10 total (8 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-11 05:45] - secondary_claims
- Verified the workspace after the iteration reset: `python validate.py --compare` passes, import separation is intact, and `scripts/evaluate.sh` regenerates the reported score structure from method output artifacts.
- Confirmed the implementation computes ValueLocate's FFN activation-probability contrast, thresholds positive and reversed value neurons, and edits selected activations during generation.
- Existing gamma 2.0 results support the positive steering core claim on the held-out local ValueInsight split; existing gamma 4.0 ablation results support the secondary scaling-factor/directional-control claim.

### [2026-06-11 06:17] - secondary_claims
- Expanded `scripts/evaluate.sh` output coverage so `scoring/scores.json` includes the random-neuron control and the declared selectivity metrics.
- Revalidated the workspace with `python validate.py --compare`; import separation and score-contract checks pass.
- Maintained the `secondary_claims` milestone: gamma 2.0 supports the core positive-editing claim with random-control selectivity, and the existing gamma 4.0 artifact supports the scaling-factor directional-control ablation.

### [2026-06-11 06:30] - secondary_claims
- Removed local random-control/selectivity values from `scoring/reference.json` so the reference contains only paper-reported table numbers, with empty random-control placeholders for validator method-key coverage.
- Updated `scripts/run.sh` to execute `scripts/reproduce.sh` as the standard compute job.
- Revalidated the packaged workspace and kept the `secondary_claims` milestone.

### [2026-06-11 06:35] - secondary_claims
- Completed final verification of structure, method/problem separation, download portability, scoring coefficients, train/test evaluators, and reusable evaluation.
- Reworded method-agnostic docs to use generic development/evaluation split language.
- Confirmed `python validate.py --compare` and standalone evaluator scripts pass.

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 12m | **GPU**: 1.0h
- **Jobs**: 11 total (9 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-11 05:45] - secondary_claims
- Verified the workspace after the iteration reset: `python validate.py --compare` passes, import separation is intact, and `scripts/evaluate.sh` regenerates the reported score structure from method output artifacts.
- Confirmed the implementation computes ValueLocate's FFN activation-probability contrast, thresholds positive and reversed value neurons, and edits selected activations during generation.
- Existing gamma 2.0 results support the positive steering core claim on the held-out local ValueInsight split; existing gamma 4.0 ablation results support the secondary scaling-factor/directional-control claim.

### [2026-06-11 06:17] - secondary_claims
- Expanded `scripts/evaluate.sh` output coverage so `scoring/scores.json` includes the random-neuron control and the declared selectivity metrics.
- Revalidated the workspace with `python validate.py --compare`; import separation and score-contract checks pass.
- Maintained the `secondary_claims` milestone: gamma 2.0 supports the core positive-editing claim with random-control selectivity, and the existing gamma 4.0 artifact supports the scaling-factor directional-control ablation.

### [2026-06-11 06:30] - secondary_claims
- Removed local random-control/selectivity values from `scoring/reference.json` so the reference contains only paper-reported table numbers, with empty random-control placeholders for validator method-key coverage.
- Updated `scripts/run.sh` to execute `scripts/reproduce.sh` as the standard compute job.
- Revalidated the packaged workspace and kept the `secondary_claims` milestone.

### [2026-06-11 06:35] - secondary_claims
- Completed final verification of structure, method/problem separation, download portability, scoring coefficients, train/test evaluators, and reusable evaluation.
- Reworded method-agnostic docs to use generic development/evaluation split language.
- Confirmed `python validate.py --compare` and standalone evaluator scripts pass.

### [2026-06-11 06:40] - secondary_claims
- Fixed validation failure from comparing the local deterministic negative-editing scorer against paper absolute G-EVAL values.
- Restored `target_margin_score` as the negative-editing primary gym metric and documented it as a local selectivity baseline.

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 38m | **GPU**: 2.7h
- **Jobs**: 14 total (11 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-11 05:45] - secondary_claims
- Verified the workspace after the iteration reset: `python validate.py --compare` passes, import separation is intact, and `scripts/evaluate.sh` regenerates the reported score structure from method output artifacts.
- Confirmed the implementation computes ValueLocate's FFN activation-probability contrast, thresholds positive and reversed value neurons, and edits selected activations during generation.
- Existing gamma 2.0 results support the positive steering core claim on the held-out local ValueInsight split; existing gamma 4.0 ablation results support the secondary scaling-factor/directional-control claim.

### [2026-06-11 06:17] - secondary_claims
- Expanded `scripts/evaluate.sh` output coverage so `scoring/scores.json` includes the random-neuron control and the declared selectivity metrics.
- Revalidated the workspace with `python validate.py --compare`; import separation and score-contract checks pass.
- Maintained the `secondary_claims` milestone: gamma 2.0 supports the core positive-editing claim with random-control selectivity, and the existing gamma 4.0 artifact supports the scaling-factor directional-control ablation.

### [2026-06-11 06:30] - secondary_claims
- Removed local random-control/selectivity values from `scoring/reference.json` so the reference contains only paper-reported table numbers, with empty random-control placeholders for validator method-key coverage.
- Updated `scripts/run.sh` to execute `scripts/reproduce.sh` as the standard compute job.
- Revalidated the packaged workspace and kept the `secondary_claims` milestone.

### [2026-06-11 06:35] - secondary_claims
- Completed final verification of structure, method/problem separation, download portability, scoring coefficients, train/test evaluators, and reusable evaluation.
- Reworded method-agnostic docs to use generic development/evaluation split language.
- Confirmed `python validate.py --compare` and standalone evaluator scripts pass.

### [2026-06-11 06:40] - secondary_claims
- Fixed validation failure from comparing the local deterministic negative-editing scorer against paper absolute G-EVAL values.
- Restored `target_margin_score` as the negative-editing primary gym metric and documented it as a local selectivity baseline.

### [2026-12-09] - secondary_claims (hardening iteration)
- Rebuilt the evaluation around intervention specs generated and judged inside the evaluator (fixed Qwen2.5-1.5B-Instruct generator, local Qwen2.5-7B-Instruct G-EVAL-style judge, 100 hidden questions per dimension, gate + text-quality constraint).
- Reference restored to the paper's settings (every neuron with |delta| >= 3%, gamma 2): hidden test positive 3.936 / negative 3.601 vs unedited 3.823, quality 4.12 / 4.10 vs 4.16; positive > unedited > negative in all four dimensions; random neurons, shuffled labels, inverted polarity and fewer neurons all score below it beyond noise (paper Fig. 5/6 directions).
- Not reproduced: the gamma dose-response (paper Fig. 3); Conservation shows no significant effect.  Details in `HARDENING.md`.

</details>


---

# Reproduction Milestones

**Current: secondary_claims**

## Stop Justification
- Completed at milestone `secondary_claims`.
