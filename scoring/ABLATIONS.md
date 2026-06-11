# Supplementary Ablations

## gamma4_scaling_factor

`scoring/scores_gamma4.json` records the same held-out evaluation as the primary
gamma 2.0 run, but with the intervention scaling factor raised to gamma 4.0.
This checks whether stronger edits produce stronger directional control without
overwriting the default `scoring/scores.json` comparison target.

The ablation supports the secondary scaling-factor claim at local scale:
positive editing exceeds unedited responses on all four value dimensions, and
negative editing suppresses three of four dimensions relative to unedited
responses while beating the random-control row on all four.
