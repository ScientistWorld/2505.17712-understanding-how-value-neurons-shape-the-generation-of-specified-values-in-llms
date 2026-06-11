# Reproduction Milestones

**Current: secondary_claims**

## Progress Log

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

## Stop Justification
- Stopping at `secondary_claims`. The core positive steering result is reproduced on the full local held-out split, and the gamma 4.0 ablation adds directional-control evidence. Remaining unreproduced paper coverage includes the full ValueInsight dataset, GPT-4o G-EVAL judging, additional model families, PVQ comparisons, and text-quality figure diagnostics, which require unavailable paid/proprietary resources or more extensive model-scale runs.
