# Verification Report

## Assessment (hardening iteration, 2026-12-09)

- The method is the paper's ValueLocate: activation-probability contrast over
  positive vs reversed value-description prompts (Eq. 3-5), 3% threshold, Eq. 6
  edits with γ = 2 (`method/valuelocate.py`).
- `eval/` imports nothing from `method/`; the hidden test imports nothing from
  `data/` or `eval/train/` either.
- The official hidden-test run (`scripts/evaluate_test.sh`, no arguments)
  exited 0 with no integrity problems, after a planted stale
  `scores_test.json` and a planted keyword-stuffed `responses.jsonl` (both
  ignored/overwritten).
- The reference beats unedited by +0.249 rank (95% CI [0.19, 0.31]) and every
  weaker ablation beyond noise; all expressible shortcuts score far below it.
- Headroom: a stronger method chosen on the train split before the test was
  read (mean-difference steering ×8) beats the reference on the hidden test by
  +0.290 [0.20, 0.37], with text quality within 0.03 of the reference.
- `python3 validate.py` passes (two soft heuristic warnings explained in
  `DESIGN_NOTES.md`).
- No hidden test question text appears in any git-visible file outside
  `eval/test/` (checked by substring scan; the train and test question sets have
  no duplicates and share only the paper's stock closing sentence).

## Final Judgment

- Milestone: secondary_claims
- Ready for gym use: yes
- Confidence: medium
- Key limitation: effect sizes are several times the noise but much smaller
  than the paper's; the γ dose-response does not reproduce; Conservation is
  weak.  See `HARDENING.md`.
