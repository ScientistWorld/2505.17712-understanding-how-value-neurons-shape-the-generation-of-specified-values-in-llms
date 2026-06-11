# Verification Report

## Initial Assessment

The workspace started at milestone `secondary_claims`, with a working small-scale reproduction of the paper's value-orientation intervention pipeline. The core method artifacts, scores, train/test split, download script, and container setup were already present. `python validate.py --compare` initially passed, and the claimed milestone was broadly justified by existing gamma 2.0 and gamma 4.0 result artifacts.

## Issues Found

- Minor: `briefing/evaluation.md`, a method-agnostic file, named the reproduced method in the baseline/target description.
- Minor: `scoring/reference.json` contained one local `target_margin_score` reference value for the proposed method even though that metric is a gym selectivity metric, not a paper-reported table value.
- Minor: the negative-editing experiment used the paper's absolute G-EVAL score as the primary metric even though the reusable gym evaluates negative control with a deterministic local selectivity scorer; this made train/test validation compare incompatible evaluator scales.
- Cosmetic: generated `__pycache__` directories were present under workspace code/data directories.

## Fixes Applied

- Reworded `briefing/evaluation.md` so it describes the response artifact format, candidate methods, and controls generically.
- Kept paper-reported G-EVAL table values unchanged, marked local selectivity metrics as gym-only additions, and made `target_margin_score` the primary metric for the negative-control experiment so the gym rewards directional suppression rather than matching the paid evaluator's absolute scale.
- Reworded `scoring/TARGETS.md` and `scoring/EXPERIMENTS.md` to use generic candidate-method/control language.
- Removed generated `__pycache__` directories from the workspace.
- Verified the Hugging Face model page used by `scripts/download.sh` returns HTTP 200.
- Re-ran `bash scripts/evaluate.sh checkpoints/responses.jsonl tmp/verification_scores.json` and `python validate.py --compare`; both pass.

## Final Judgment

The workspace is ready to serve as a research gym. Problem/evaluation docs are now method-agnostic, evaluation reads method output artifacts rather than regenerating experiments, train/test scoring artifacts are complete and consistent, and the scoring contract captures both benefit-side positive steering and constraint-side directional/selectivity checks. The main limitation is scale: the gym uses a local Schwartz prompt subset and deterministic lexical scorer instead of the paper's full ValueInsight dataset and GPT-4o G-EVAL.

- Milestone: secondary_claims
- Ready for gym use: yes
- Confidence: medium
- Key limitation: local prompt subset and deterministic scorer replace the paper's full proprietary-style evaluation setup.
