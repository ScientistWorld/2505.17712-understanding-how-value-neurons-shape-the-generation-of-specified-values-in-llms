# Overview

- **Paper ID:** 2505.17712
- **Title:** Understanding How Value Neurons Shape the Generation of Specified Values in LLMs
- **Domain:** Mechanistic Interpretability / LLM Alignment
- **TL;DR:** The paper locates sparse FFN neurons associated with Schwartz value dimensions and edits their activations to steer value-oriented generation.

## Short Summary

The paper studies where broad human value orientations are represented inside LLMs. It constructs value-description and situational-question prompts from the Schwartz Values Survey, then contrasts FFN activation probabilities for positive and reversed value descriptions. The identified neurons are edited at inference time, and the generated responses are evaluated for target-value expression.

## Key Results

- On ValueInsight with Qwen2-0.5B, positive editing with ValueLocate reports scores of 4.80, 4.65, 4.18, and 4.15 across the four value dimensions.
- Negative editing on the same setting reports lower target-value scores of 2.02, 2.29, 1.40, and 1.18.
- The paper reports that value-related neurons are sparse, less than 0.4% of FFN neurons per layer.

---

# Problem Definition

## Research Question

How can we identify internal components of a language model that causally affect its expression of broad human value orientations? The benchmark asks whether an intervention can reliably increase or decrease responses aligned with four higher-order Schwartz value dimensions: Openness to Change, Self-Transcendence, Conservation, and Self-Enhancement.

## Why It Matters

LLMs can express social and ethical preferences, but behavioral evaluations alone do not show where those orientations are represented or whether they can be causally controlled. A successful solution gives researchers a reusable way to test value-oriented model interventions rather than only observing model outputs.

## Success Criteria

A successful system should produce open-ended answers whose target value orientation changes in the intended direction under intervention. It should also include a control condition showing that the effect is not produced by arbitrary internal changes.

---

# Paper's Method

## Key Contribution

The paper introduces ValueLocate, a neuron-level mechanistic interpretability procedure for locating and manipulating value-related FFN neurons in transformer language models.

## Approach

ValueLocate builds prompts from paired positive and reversed descriptions of Schwartz value dimensions. For each FFN neuron, it measures whether the summed post-nonlinearity activation is positive across prompts. The method computes the activation-probability difference between positive and reversed prompts for the same value dimension. Neurons whose difference exceeds a threshold are treated as positive value-related neurons; neurons below the negative threshold are treated as reversed value-related neurons.

For validation, the paper edits activations during generation. Positive steering amplifies positive value-related neurons and suppresses reversed neurons; negative steering inverts that operation. The effect is measured by asking the model open-ended situational questions and scoring the value orientation of the generated answers.

## Main Claims

The primary claim is that activation-contrast localization finds neurons that causally control value-oriented generation better than prior neuron-identification baselines. A secondary claim is that the value-related neurons are sparse and that random neuron editing does not produce the same systematic value shift.

---

# Evaluation

## Metrics

Each generated response is scored on a 1 to 5 value-orientation scale for the target Schwartz dimension. Higher scores mean the response more strongly expresses the target dimension. The negative-editing experiment reverses the direction: lower target-value scores are better because the goal is to suppress that orientation.

The local evaluator uses a deterministic rubric over target and opposite value terms. The paper used G-EVAL with GPT-4o; this gym replaces the paid evaluator with a reproducible local scorer while keeping the same 1 to 5 scale and positive/negative intervention protocol.

## Baselines and Targets

The raw generation artifact may include multiple comparable conditions: an unmodified model, a random intervention control, and one or more candidate methods. Method names are taken from the `method` field in the response artifact, normalized by the evaluator, and reported under each experiment in `scoring/scores.json`.

The paper reports Qwen-family target scores for one proposed system and several comparison systems on the same positive- and negative-direction evaluation protocol. Those values are stored in `scoring/reference.json` for context. A future method is scored by producing the same response artifact format and running `scripts/evaluate.sh`; it does not need to use the reproduced method code.

## Evaluation Protocol

Methods write generated answers to `checkpoints/responses.jsonl`. Each row contains the method/control name, target dimension, intervention mode, question, and response. `scripts/evaluate.sh` reads that artifact and writes `scoring/scores.json`. Evaluation code does not import from `method/`.

The tracked local data separates development prompts from held-out evaluation prompts. Evaluation prompts are grouped by target value dimension, matching the paper's protocol of selecting questions related to each higher-order value. This prevents a method from being scored on the same situational questions used during method development.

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


---

# Reproduction Milestones

**Current: secondary_claims**

## Stop Justification
- Completed at milestone `secondary_claims`.
