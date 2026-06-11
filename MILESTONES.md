# Reproduction Milestones

**Current: secondary_claims**

## Progress Log

### [2026-06-11 05:42] - secondary_claims
- Implemented and validated the paper's ValueLocate activation-contrast neuron localization and inference-time FFN activation editing.
- Reproduced the core positive value-steering claim on held-out local ValueInsight-style questions with an unedited and random-neuron control.
- Added a gamma 4.0 scaling-factor ablation that supports the secondary directional-control claim at local scale.

### [2026-06-11 05:43] - secondary_claims
- Continuation audit restored the milestone from the reset `core_claim_plus` starting point.
- Confirmed `method/` implements ValueLocate's activation-contrast localization and inference-time activation editing rather than a surrogate.
- Regenerated `scoring/scores.json` and `scoring/scores_gamma4.json` from saved response artifacts with `scripts/evaluate.sh`; both matched the committed scores, and `python validate.py --compare` passed.

## Stop Justification
- Completed at milestone `secondary_claims`.
