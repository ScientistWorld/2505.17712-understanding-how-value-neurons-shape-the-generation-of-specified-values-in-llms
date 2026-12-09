# Paper's Method

## Key Contribution

The paper introduces ValueLocate, a neuron-level mechanistic interpretability
procedure for locating and manipulating value-related FFN neurons in
transformer language models.

## Approach

ValueLocate builds prompts from paired positive and reversed descriptions of
Schwartz value dimensions combined with situational questions.  For each FFN
neuron it sums the post-nonlinearity gate activation over the prompt tokens and
records whether the sum is positive; the activation probability is the fraction
of prompts for which it is.  The difference of activation probabilities
between positive and reversed prompts (delta) marks positive value neurons
(delta >= 3%) and reversed value neurons (delta <= -3%).

For validation, the paper edits activations during generation.  Positive
steering amplifies positive value neurons by (1 + gamma * delta) and clamps
reversed neurons to at most 0; negative steering inverts the roles (gamma = 2).
The effect is measured by asking open-ended situational questions and judging
the value orientation and quality of the answers.

## In this gym

`method/valuelocate.py locate` computes delta on the fixed generator from
`data/valueinsight/descriptions.json` x `train_questions.json`;
`method/valuelocate.py export` turns delta into the intervention spec
`checkpoints/interventions/valuelocate.json` (every neuron with |delta| >= 3%,
gamma = 2, the paper's settings).  `bash scripts/method.sh` runs both.

## Main Claims

The primary claim is that activation-contrast localization finds neurons that
causally control value-oriented generation in both directions, better than
prior neuron-identification baselines.  A secondary claim is that random
neuron editing does not produce the same systematic value shift, at small cost
to text quality.
