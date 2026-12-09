# Progress

## Current state (hardening iteration, 2026-12-09)

The gym now evaluates **intervention specs**, not agent-written text.  A method
writes `checkpoints/interventions/<name>.json` (FFN neuron edits per value
dimension and direction); the evaluator applies it to the fixed
Qwen2.5-1.5B-Instruct, generates greedy answers to situational questions, and
scores them with a fixed local Qwen2.5-7B-Instruct G-EVAL-style judge (value
orientation, text quality, relevance), gating degenerate answers.  The hidden
test has 100 questions per dimension in `eval/test/questions.json`; the visible
train split has 40 per dimension in `data/valueinsight/`.

The method is ValueLocate with the paper's settings: activation-probability
contrast over the paper-generated descriptions × train questions, every neuron
with |δ| ≥ 3% (14-19k per dimension), Eq. 6 edits with γ = 2.

Hidden-test results (`scoring/scores_test.json`):

| | positive avg ↑ | negative avg ↓ | quality pos / neg |
|---|---|---|---|
| unedited | 3.823 | 3.823 | 4.157 / 4.157 |
| random_neurons | 3.829 | 3.794 | 4.141 / 4.149 |
| valuelocate | 3.936 | 3.601 | 4.123 / 4.098 |

Positive > unedited > negative in all four dimensions; positive − negative is
beyond paired-bootstrap noise for Openness, Self-Transcendence and
Self-Enhancement; Conservation barely moves.  Random neurons, shuffled labels,
polarity inversion, fewer neurons and less localization data all score below
the reference beyond noise.  See `HARDENING.md` for the full audit.

## Jobs this iteration

- `fe4f2e90-91f` (cancelled after 60 min): first hardened evaluator with a
  top-1000 neuron reference; the reference beat unedited only through negative
  editing (+0.099).  Archived in `redteam/hardening/first_job/`.
- `4d467c27-b05` (rc 0): data regenerated with the paper's prompts, paper's
  all-|δ| ≥ 3% rule chosen by a pre-registered train-split rule, official
  train/test runs, 18 variants and shortcuts through the hidden test.
- `47ceb1f6-ff6` (rc 0), the headroom check: five stronger honest
  candidates were scored on train, and the pre-registered train-selected one,
  mean-difference steering ×8, beats the reference on the hidden test by
  +0.290 [0.20, 0.37].  ValueLocate + steering ×4 / ×2 also beat it, by
  +0.181 / +0.097 (`redteam/hardening/test_headroom_ranks.md`).

## History (earlier iterations, superseded)

Earlier iterations used a keyword rubric over agent-written answers and 80
layer-balanced neurons; the red-team audit (`REDTEAM.md`) showed the reference
could not be told apart from no intervention and that text-level shortcuts won.
Those evaluators (`eval/score_responses.py`, ...) and their score files were
removed in this iteration.

## Deviations from the paper

- Model: Qwen2.5-1.5B-Instruct instead of Qwen2-0.5B (same family, fits budget).
- Judge: local Qwen2.5-7B-Instruct (single pass, probability-weighted 1-5)
  instead of GPT-4o G-EVAL averaged over 10 runs.
- Data: ValueInsight-style descriptions and questions regenerated locally with
  the paper's Appendix A prompts (≈26 descriptions per polarity, 40 train / 100
  test questions per dimension) instead of the released 15k-item dataset.
- Paper baselines LPIP / QRNCA / CGVST not implemented; their table values are
  kept as `_paper_*` context rows.
- The γ dose-response (paper Fig. 3) does not reproduce at this scale.
