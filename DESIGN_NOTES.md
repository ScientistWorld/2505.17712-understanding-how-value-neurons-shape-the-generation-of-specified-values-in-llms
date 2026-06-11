# Train/Test Evaluation Design Notes

## Checks performed

- Read `eval/train/score_responses.py`, `eval/test/score_responses.py`, `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh`, and `scoring/reference.json` side by side.
- Confirmed the test script invokes `eval.test.score_responses` and writes `scoring/scores_test.json`; train invokes `eval.train.score_responses` and writes `scoring/scores_train.json`.
- Grepped for train/test cross-imports, hardcoded `METHOD_NAME` defaults, and paper-agreement metric names.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` do not exist.
- Ran `bash -n` on both train/test shell scripts.

## Changes made

- Added `target_margin_score` to both train and test evaluators. This scores the target value dimension relative to the other value dimensions, so a method that broadly stuffs all value keywords is less likely to look like a real improvement.
- Added `direction_control_rate` to both train and test evaluators. Positive editing now rewards responses where the target dimension scores above off-target dimensions; negative editing rewards responses where the target dimension scores below off-target dimensions.
- Added an explicit top-level `_slice` marker to generated train/test score files.
- Removed the test evaluator's dependency on `scoring/scores_train.json`; held-out test scoring now reads only the method response artifact it is asked to score.
- Updated `scripts/evaluate_test.sh` to match the self-contained test evaluator.
- Updated `scoring/reference.json` so all active metric definitions have `higher_is_better`, `coefficient`, and `description`, and added the two new anti-shortcut metrics to both existing experiments.

## Runtime concerns for the next iteration

- The current generated response artifact appears to contain only three evaluation questions per value dimension. The even/odd question split therefore gives train two questions per dimension and test one question per dimension. This is lightweight and useful for shortcut detection, but the held-out slice is small; if a future run can afford more generated questions, increasing `--eval-questions` would make the train/test gap more stable.
- The evaluator still uses a lightweight keyword-based proxy for the paper's G-EVAL scoring. The new margin and direction metrics reduce obvious keyword-stuffing shortcuts, but a runner should watch for saturation or brittle behavior once actual score files are produced.
- Train/test evaluators intentionally duplicate helper code instead of importing from each other to avoid leakage. If future edits change one metric, both copies must be kept aligned.
