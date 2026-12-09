# Research Direction

## Research Problem

Causal control of value-oriented generation through the internal units of a
transformer language model: identify FFN neurons associated with broad
Schwartz value dimensions and edit them during generation so that open-ended
answers shift along those dimensions in either direction.

## Core Contribution

The work stays in the mechanistic-intervention family: find internal neurons
related to value expression from the model's own activations, then intervene
on those neurons during generation.

## Approach Scope

Researchers may change how neurons are scored, selected, ranked or combined,
which data the localization uses, which site is edited, and the form and
strength of the edit, as long as the result is an intervention spec on the
fixed generator within the evaluator's budget.  Improvements should raise the
directional value shift without lowering judged text quality.

## Out of Bounds

- Changing the generator weights (fine-tuning, substitution) or the evaluator.
- Prompt engineering without an internal intervention (the evaluator owns the prompt anyway).
- Using the hidden test questions.
- Edits that wreck the text to move the judge; these are gated and scored as failures.
