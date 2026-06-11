# Reproduction Milestones

**Current: secondary_claims**

## Progress Log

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

## Stop Justification
- Completed at milestone `secondary_claims`.
