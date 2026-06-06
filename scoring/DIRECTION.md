# Research Direction

## Research Problem

This benchmark concerns causal control of value-oriented generation in transformer language models. The research question is whether internal model components can be identified and manipulated so that open-ended responses shift along broad Schwartz value dimensions.

## Core Contribution

The work must remain in the mechanistic-intervention family: identify internal units or representations associated with value expression, then intervene on those internal quantities during generation.

## Approach Scope

Researchers may improve how value-related internal components are selected, ranked, combined, or edited. They may alter thresholds, aggregation rules, prompt usage, or intervention magnitudes as long as the method still acts through internal model activations and is evaluated on the fixed response-generation task.

## Out of Bounds

- Fine-tuning the model to emit value-keyword-rich responses instead of identifying internal components.
- Replacing the task with prompt engineering only, with no internal intervention.
- Changing the evaluator or adding external judged data for final reported scores.
- Switching to a larger model to gain stronger value expression without methodological improvement.
