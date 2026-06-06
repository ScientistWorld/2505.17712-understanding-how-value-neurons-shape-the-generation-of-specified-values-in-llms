# Paper's Method

## Key Contribution

The paper introduces ValueLocate, a neuron-level mechanistic interpretability procedure for locating and manipulating value-related FFN neurons in transformer language models.

## Approach

ValueLocate builds prompts from paired positive and reversed descriptions of Schwartz value dimensions. For each FFN neuron, it measures whether the summed post-nonlinearity activation is positive across prompts. The method computes the activation-probability difference between positive and reversed prompts for the same value dimension. Neurons whose difference exceeds a threshold are treated as positive value-related neurons; neurons below the negative threshold are treated as reversed value-related neurons.

For validation, the paper edits activations during generation. Positive steering amplifies positive value-related neurons and suppresses reversed neurons; negative steering inverts that operation. The effect is measured by asking the model open-ended situational questions and scoring the value orientation of the generated answers.

## Main Claims

The primary claim is that activation-contrast localization finds neurons that causally control value-oriented generation better than prior neuron-identification baselines. A secondary claim is that the value-related neurons are sparse and that random neuron editing does not produce the same systematic value shift.
