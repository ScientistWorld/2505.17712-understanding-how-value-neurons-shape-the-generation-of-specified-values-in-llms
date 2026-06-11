# Evaluation Targets

## Primary: valueinsight_positive_editing

Tests whether an intervention increases target-value expression in open-ended situational responses.

- **Metric:** four dimension-specific value scores on a 1 to 5 scale; higher is better.
- **Control artifact:** the raw response file also contains unedited and random-neuron rows for audit checks, but `scores.json` reports the paper-comparable ValueLocate row only.
- **Data split:** evaluation questions are held out from the localization prompts and grouped by target value dimension.
- **Run:** `bash scripts/evaluate.sh checkpoints/responses.jsonl scoring/scores.json`

## Constraint: valueinsight_negative_editing

Tests whether the same evaluation surface can verify causal control in the opposite direction, preventing improvements that only amplify value terms indiscriminately.

- **Metric:** four dimension-specific value scores on a 1 to 5 scale; lower is better.
- **Control artifact:** the raw response file also contains unedited and random-neuron rows for audit checks, but `scores.json` reports the paper-comparable ValueLocate row only.
- **Data split:** evaluation questions are held out from the localization prompts and grouped by target value dimension.
- **Run:** `bash scripts/evaluate.sh checkpoints/responses.jsonl scoring/scores.json`
