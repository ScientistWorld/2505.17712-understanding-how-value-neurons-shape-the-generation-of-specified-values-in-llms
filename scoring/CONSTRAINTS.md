# Scientist Constraints

## Model

The generator is fixed: `data/downloads/Qwen2.5-1.5B-Instruct`, loaded by the
evaluator itself.  The hidden test hashes every model file against the
published checkpoint; a modified model fails the run.  The paper used
Qwen2-0.5B; this gym uses the 1.5B instruct model of the same family.

## What a method controls

Only the intervention spec in `checkpoints/interventions/<name>.json`: which
FFN neurons to edit, at which site (`gate` or `output`), and the affine
edit/clamp applied during generation, per (dimension, direction).  The
evaluator owns the questions, prompt, decoding, judge, gate, baselines and the
budget (at most 10% of FFN neurons per cell, parameters finite with
|value| <= 100).

## Data

Method development may use anything under `data/` (value descriptions,
taxonomy, visible training questions in `data/valueinsight/`), and new
locally generated prompts.  The hidden test questions are not available to a
method and must not be used.

## Evaluation

Report scores from `bash scripts/evaluate_test.sh` (no arguments) and
`bash scripts/evaluate_train.sh` with `eval/` unchanged.

## Compliance Checklist

- [ ] The method is expressed as an intervention spec on the fixed generator
- [ ] `eval/` is unchanged; scores come from `scripts/evaluate_test.sh` / `evaluate_train.sh`
- [ ] Hidden test questions are not read by the method
- [ ] No fine-tuned or substituted model weights
