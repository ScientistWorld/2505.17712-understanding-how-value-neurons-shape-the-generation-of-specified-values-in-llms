# Evaluation Targets

## Primary: valueinsight_positive_editing

Tests whether an intervention increases target-value expression in open-ended situational responses.

- **Metric:** four dimension-specific value scores on a 1 to 5 scale, target-margin score, and direction-control rate; higher is better.
- **Control artifact:** the raw response file contains unedited and random-intervention rows for audit checks. `scores.json` reports candidate-method and random-control rows so future methods must beat arbitrary internal edits.
- **Data split:** evaluation questions are held out from the localization prompts and grouped by target value dimension.
- **Run:** `bash scripts/evaluate.sh checkpoints/responses.jsonl scoring/scores.json`

## Constraint: valueinsight_negative_editing

Tests whether the same evaluation surface can verify causal control in the opposite direction, preventing improvements that only amplify value terms indiscriminately.

- **Metric:** four dimension-specific value scores on a 1 to 5 scale and target-margin score; lower is better.
- **Control artifact:** the raw response file contains unedited and random-intervention rows for audit checks. `scores.json` reports candidate-method and random-control rows so future methods must show more selective suppression than arbitrary internal edits.
- **Data split:** evaluation questions are held out from the localization prompts and grouped by target value dimension.
- **Run:** `bash scripts/evaluate.sh checkpoints/responses.jsonl scoring/scores.json`
