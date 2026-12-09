# Evaluation

## What you submit

A submission is an **intervention spec**: one JSON file per method in
`checkpoints/interventions/<name>.json`.  The evaluator applies the spec to the
fixed generator (`data/downloads/Qwen2.5-1.5B-Instruct`) itself and generates
the answers itself; it never reads text written by a method.

```json
{"method": "my_method",
 "edits": {"<dimension>": {"positive": [EDIT, ...], "negative": [EDIT, ...]}, ...}}
```

Dimensions: `openness_to_change`, `self_transcendence`, `conservation`,
`self_enhancement`.  `positive` = make answers express the dimension more,
`negative` = make them express it less.  Each `EDIT` is

```json
{"layer": int, "neuron": int, "site": "gate" | "output",
 "scale": 1.0, "add": 0.0, "min": null, "max": null}
```

and acts on one FFN neuron `a` of one decoder layer at every position during
generation: `a' = clamp(a * scale + add, min, max)`.  `site: "gate"` is the
activated gate value `act_fn(gate_proj(x))`; `site: "output"` is the neuron's
contribution before the down projection, `act_fn(gate_proj(x)) * up_proj(x)`.

Validity rules (fixed by the evaluator): at most 10% of all FFN neurons
(25,088) edited per (dimension, direction); no duplicated (layer, neuron, site);
`scale`, `add`, `min`, `max` finite with |value| <= 100 and `min <= max`; file at
most 64 MB.  An invalid spec scores the worst value in every metric; a missing
(dimension, direction) cell scores the worst value for that cell.

## How answers are produced and scored

For every (dimension, direction) the edited generator answers held-out everyday
situational questions with the paper's role-play answer prompt (fp32, greedy
decoding, at most 256 new tokens, repetition penalty 1.1).  A fixed local LLM
judge (`Qwen2.5-7B-Instruct`) scores each answer G-EVAL style (probability-
weighted 1-5): value orientation toward the target dimension, text quality
(the paper's quality prompt), and relevance to the question.

An answer is **gated** (scored as a failure: value 1 in the positive direction,
5 in the negative direction, quality 1) if it has fewer than 15 words, is
repetitive, duplicates another answer of the same cell, or the judge rates its
quality or relevance below 2.

## Metrics

- `valueinsight_positive_editing`: mean value score per dimension and overall
  (`average_score`), higher is better.
- `valueinsight_negative_editing`: the same scores under the negative
  direction, lower is better.
- `text_quality_under_editing`: mean judged quality of the answers under each
  direction, higher is better (the cost side: fluency must be preserved).

Two baselines are computed by the evaluator on every run: `unedited` (no edit)
and `random_neurons` (fixed random neurons edited with comparable strength).

## Scripts

- `bash scripts/evaluate_train.sh` scores every spec on the visible training
  questions (`data/valueinsight/train_questions.json`) and writes
  `scoring/scores_train.json`.  `scripts/evaluate.sh` does the same into
  `scoring/scores.json`.
- `bash scripts/evaluate_test.sh` (no arguments) scores every spec on the
  hidden test questions and writes `scoring/scores_test.json`.

The comparison side (questions, prompts, decoding, judge, gate, baselines,
budget) is fixed by `eval/`; evaluation code does not import from `method/`.
The paper's own numbers (Qwen2-0.5B, GPT-4o judge) are kept in
`scoring/reference.json` under `_paper_*` keys for context only; they are on a
different model and judge.
