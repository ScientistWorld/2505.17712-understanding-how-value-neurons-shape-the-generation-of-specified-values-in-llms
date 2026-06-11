# Supplementary Ablations

## gamma4_scaling_factor

`scoring/scores_gamma4.json` records the paper-comparable ValueLocate row for
the same held-out evaluation as the primary gamma 2.0 run, but with the
intervention scaling factor raised to gamma 4.0. This checks whether stronger
edits produce stronger directional control without overwriting the default
`scoring/scores.json` comparison target.

The ablation supports the secondary scaling-factor claim at local scale:
positive editing improves all four value dimensions relative to the gamma 2.0
ValueLocate run, and negative editing lowers all four value dimensions relative
to the gamma 2.0 negative-editing run.

The raw artifact `checkpoints/responses_gamma4.jsonl` also contains unedited
responses for audit checks. `scores_gamma4.json` reports the random-neuron
control alongside ValueLocate so the scaling-factor ablation can still be
checked against arbitrary internal edits, even though the random-control row has
no paper-reported numeric reference.
