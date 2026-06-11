# Reproduction Milestones

**Current: secondary_claims**

## Progress Log

### [2026-06-11 05:45] - secondary_claims
- Verified the workspace after the iteration reset: `python validate.py --compare` passes, import separation is intact, and `scripts/evaluate.sh` regenerates the reported score structure from method output artifacts.
- Confirmed the implementation computes ValueLocate's FFN activation-probability contrast, thresholds positive and reversed value neurons, and edits selected activations during generation.
- Existing gamma 2.0 results support the positive steering core claim on the held-out local ValueInsight split; existing gamma 4.0 ablation results support the secondary scaling-factor/directional-control claim.

## Stop Justification
- Completed at milestone `secondary_claims`.
