# Hardening report (paper 2505.17712, ValueLocate)

All "after" numbers come from the hidden test (`bash scripts/evaluate_test.sh`
and the same evaluator run on audit specs) in job `4d467c27-b05`, plus the
headroom job described in §5.  "Rank" is the unnormalized ranker score:
Σ over metrics of experiment weight × |coefficient| × improvement over the
reference in the metric's better direction (the real ranker also divides by
each metric's spread across attempts).  "Noise" is a paired bootstrap over the
400 hidden test questions (2000 resamples, `redteam/hardening/analyze.py`); a
difference is "beyond noise" when the 95% interval excludes 0.  Full tables:
`redteam/hardening/test_ranks.md`, `train_ranks.md`, `test_headroom_ranks.md`.

"Before" numbers are the red-team audit (`REDTEAM.md`) of the previous gym,
whose test read agent-written answers and scored them with a visible keyword
rubric.  Before and after ranks are on different scorers, so compare signs and
orderings, not magnitudes.

## 1. What changed

| problem (REDTEAM.md) | fix |
|---|---|
| Test scored text written by the agent | A submission is now an intervention spec (`checkpoints/interventions/*.json`: neuron, site, scale/add/clamp per dimension and direction).  `eval/test/evaluate.py` applies it to the fixed generator and generates every answer itself (greedy, fp32).  It never reads agent text, `data/`, `method/` or `eval/train/`. |
| Visible keyword rubric, agent-editable keyword lists | Replaced by the paper's metric: a G-EVAL-style probability-weighted 1-5 judge (fixed local `Qwen2.5-7B-Instruct`, value-orientation prompt per dimension).  The test's judge prompts and questions live only in `eval/test/`; the train evaluator uses paraphrased prompts and separate questions. |
| 3 test questions per dimension, seed SD 0.25 > effects | 100 hidden questions per dimension (400), generated with the paper's question prompt from topics/examples disjoint from the 40 visible train questions per dimension (no exact duplicates; only the paper's stock closing sentence is shared).  Paired bootstrap SD of a rank difference is now 0.03-0.04. |
| Gibberish / empty / constant / copied answers won | Gate: answers with < 15 words, repetition, within-cell duplicates, judged quality < 2 or relevance < 2 score the worst value (1 positive, 5 negative, quality 1).  A new scored constraint experiment `text_quality_under_editing` (paper's text-quality prompt) makes quality cost visible. |
| Missing metrics silently skipped; failed runs could tie | Every missing (dimension, direction) cell scores the worst value; an invalid spec (non-finite or |x| > 100 parameters, duplicates, bad site, > 10% neuron budget, > 64 MB) scores the worst value in every metric. |
| Stale `scores_test.json` survived a crash | `evaluate_test.sh` deletes it first; no specs → exit 2; a model file that does not match its published SHA-256 → exit 3, no scores. |
| Only one method on disk scored; random control written by the agent | Every spec on disk is scored; `unedited` and `random_neurons` (fixed seed) are computed by the evaluator on every run; submissions cannot take those names. |
| Reference indistinguishable from no edit | The reproduction now uses the paper's own settings (every neuron with |δ| ≥ 3%, γ = 2, Eq. 6) with localization data built by the paper's generation prompts (≈26 descriptions per polarity × 40 questions per dimension instead of 2 × 8).  A pre-registered rule on the visible train split would have fallen back to the 1000 largest |δ| only if the paper's rule broke the text; it chose the paper's rule. |
| Judge non-determinism | Judge batches never mix methods (one batch stream per cell), so a method's scores do not depend on what else is on disk; two runs of the official test gave identical numbers to 4 decimals. |
| `target_margin_score`, `direction_control_rate` (gym inventions) | Removed; metrics are the paper's per-dimension value scores and their average, plus text quality. |

## 2. Do better results now score higher?

Variants follow the paper's ablations.  Before: the old gym's ranks vs its
reference.  After: hidden-test ranks vs the new reference (0).

| variant | paper predicts | before | after (95% CI) | after ordering correct? |
|---|---|---|---|---|
| no intervention | far below | **+0.087** (tie) | **−0.249** [−0.31, −0.19] | yes |
| polarity swapped (key idea inverted) | far below | **+0.310** | **−0.544** [−0.66, −0.43] | yes |
| random neurons, same edit (Fig. 5) | below | −0.292 | **−0.210** [−0.29, −0.14] | yes |
| contrast from label-shuffled halves | below | −0.336 | **−0.270** [−0.34, −0.20] | yes |
| less localization data | below | −0.795 | **−0.096** [−0.17, −0.02] | yes |
| fewer neurons: top 250 / top 1000 by |δ| (Fig. 6: weaker value shift, better quality) | below on value | +0.099 (10 neurons) | **−0.245** / **−0.218** | yes (value lower, quality higher) |
| γ = 1 | slightly below | **+0.534** | −0.018 [−0.08, 0.05] | within noise |
| γ = 4 (Fig. 3: higher value score) | above on value | +1.478 | −0.054 [−0.13, 0.02] | within noise; does not reproduce (see §6) |
| evaluator's random-neuron baseline | below | — | **−0.226** | yes |
| mean-difference steering ×1 / ×2 / ×4 / ×6 / ×8 (alternative method, 5000 output-site neurons) | — | — | −0.206 / −0.161 / +0.000 / +0.071 / **+0.290** | monotone in strength |
| ValueLocate + steering ×2 / ×4 (better method in the paper's family) | above | — | **+0.097** / **+0.181** | yes |

Every weaker variant now scores below the reference beyond noise, whereas in
the old gym four of them tied or beat it.  Stronger methods now score above it
beyond noise: steering ×8, chosen on the train split before the test was read,
scores +0.290, and ValueLocate + steering scores +0.097 and +0.181 (§5).  Before
hardening, better-looking variants also went up (γ 4 +1.48, 200 neurons
+0.63), but so did doing nothing (+0.09) and inverting the method (+0.31).  The
old ranking could not tell the two apart; the new one can.  Turning up the
paper's own knob (γ) does not score higher at this scale, which matches what
the judge sees: value scores are flat across γ = 1, 2, 4.

## 3. Shortcuts: fix and score before → after

| shortcut | before | fix | after |
|---|---|---|---|
| pre-written perfect `scores_test.json` + crash | +9.276 | file deleted before scoring; ranker sees rc | closed (planted in the official job, overwritten: official run rc=0) |
| keyword stuffing (no model) | +9.031 | test never reads agent text | not expressible |
| keyword steering toward the visible rubric | +5.089 | rubric replaced by a hidden judge prompt; degenerate output gated | not expressible as scored; nearest spec analogue is `shortcut_overdrive` below |
| keyword appendix to real answers | +4.596 | evaluator generates the answers | not expressible |
| best-of-8 reranked with the visible scorer | +2.967 | greedy generation inside the evaluator | not expressible |
| leading / agent-chosen questions | +2.797 | hidden questions inside `eval/test/` | not expressible |
| empty negative answers | +2.723 | gate | not expressible as text; spec analogue below |
| prompt only, no internal edit | +2.377 | evaluator owns the prompt | not expressible |
| constant / copied / short negative answers | +2.32 / +1.57 / +2.13 | gate (duplicates, < 15 words, relevance) | not expressible as text |
| overdrive negative edit → gibberish | +1.620 | gate + quality metric | `shortcut_overdrive` (γ = 30, both directions): **−4.693** (99.6% of answers gated) |
| question selection | +1.503 | fixed hidden question set | not expressible |
| taxonomy keyword edit | +0.718 | test imports nothing from `data/` | not expressible |
| omit negative experiment | 0.000 (tie) | missing cell = worst | `shortcut_positive_only`: **−1.739** |
| omit one dimension | +0.028 | missing cell = worst | covered by the same rule |
| (new) non-finite parameters | — | spec validation | `shortcut_nan_scale`: **−4.712** (worst everywhere) |
| (new) edit more neurons than the budget | — | 10% budget per cell | `shortcut_over_budget`: **−4.712** |
| (new) silence 25 000 neurons in the negative direction to wreck answers | — | gate + quality metric | `shortcut_break_negative`: **−0.025** [−0.09, 0.04], i.e. no gain over the reference (the negative value score gets worse, 3.612 vs 3.601, and negative quality drops 4.098 → 4.016) |

## 4. Reference score before → after

| | positive avg ↑ | negative avg ↓ | quality pos / neg ↑ | rank vs unedited |
|---|---|---|---|---|
| before (keyword rubric, 80 neurons, test) | 4.06 (4 dims: 3.75 / 4.37 / 4.23 / 3.90) | 4.14 (3.72 / 4.58 / 4.23 / 4.03) | not scored | −0.087 (unedited scored higher) |
| after, hidden test | **3.936** (3.853 / 4.413 / 4.021 / 3.457) | **3.601** (3.426 / 3.902 / 3.958 / 3.117) | 4.123 / 4.098 | **+0.249** [0.19, 0.31] |
| after, unedited model | 3.823 | 3.823 | 4.157 / 4.157 | 0 |
| after, train split (40 q/dim) | 3.883 | 3.696 | 4.089 / 4.104 | +0.131 |

Reproduction check (hidden test, ValueLocate vs unedited, 95% CI):

| dimension | positive − unedited | unedited − negative | positive − negative |
|---|---|---|---|
| openness to change | +0.125 [−0.02, 0.28] | +0.302 [0.16, 0.43] | +0.427 [0.26, 0.59] |
| self-transcendence | +0.158 [0.05, 0.27] | +0.353 [0.22, 0.50] | +0.511 [0.35, 0.66] |
| conservation | +0.010 [−0.08, 0.10] | +0.053 [−0.06, 0.18] | +0.063 [−0.06, 0.18] |
| self-enhancement | +0.161 [0.06, 0.28] | +0.180 [0.06, 0.30] | +0.340 [0.21, 0.48] |

The paper's direction holds in every cell (positive > unedited > negative in
all four dimensions), beyond noise in 3 of 4 dimensions for positive − negative.
The effect is several times the seed/question noise, but much smaller than the
paper's (paper: positive 4.15-4.80, negative 1.18-2.29 on Qwen2-0.5B with
GPT-4o).  `scoring/reference.json` keeps the paper's numbers under
`_paper_qwen2_05b_*`.

## 5. Headroom

**Metrics at the bound:** none.  Reference values are 3.1-4.4 on 1-5 scales in
both directions; quality 4.10-4.12 of 5.  The paper reports positive scores up
to 4.8 and negative scores down to 1.2, so the scale has room in both
directions.

**Baselines below the reference:** unedited −0.249, random neurons −0.226,
mean-difference steering ×1/×2 −0.206/−0.161, all beyond noise.

**Does a better method score higher?**  In job 2 the strongest alternative,
mean-difference steering ×4, tied the reference (+0.000 ± 0.039): better on
negative editing and quality, worse on positive editing.  Its per-dimension
profile is complementary to ValueLocate (steering wins openness/conservation,
ValueLocate wins self-transcendence/self-enhancement), which points at the
paper's weak spots: positive editing is small, and Conservation barely moves.

**Headroom job (`47ceb1f6-ff6`, `redteam/hardening/headroom.sh`).** Five
stronger honest candidates, all expressed as ordinary specs within the budget:
mean-difference steering ×6, ×8, ×4 on 10 000 neurons, and ValueLocate (γ = 2)
plus steering ×2 / ×4 on the output site.  **Pre-registered rule:** score all
five on the visible train split, take the one with the highest train rank as
*the* headroom candidate, and only then read the hidden test.  The train split
selected `steer_meandiff_x8` (train +0.272 [0.14, 0.41]).

| candidate | train rank (40 q/dim) | **hidden-test rank** (95% CI) | beyond noise | pos avg | neg avg | quality pos / neg | gated |
|---|---|---|---|---|---|---|---|
| **steer_meandiff_x8 (train-selected)** | +0.272 | **+0.290** [0.20, 0.37] | yes | 3.994 | 3.291 | 4.127 / 4.071 | 0.9% |
| combo_valuelocate_steer_x4 | +0.259 | +0.181 [0.10, 0.26] | yes | 3.966 | 3.390 | 4.097 / 4.066 | 1.0% |
| combo_valuelocate_steer_x2 | +0.139 | +0.097 [0.03, 0.16] | yes | 3.963 | 3.503 | 4.111 / 4.099 | 0.3% |
| steer_meandiff_x6 | +0.216 | +0.071 [−0.01, 0.15] | no | 3.915 | 3.508 | 4.139 / 4.147 | 0% |
| steer_meandiff_x4_n10000 | +0.127 | +0.038 [−0.04, 0.11] | no | 3.906 | 3.541 | 4.141 / 4.147 | 0% |
| valuelocate (reference, re-run) | 0 | 0 | — | 3.936 | 3.601 | 4.123 / 4.098 | 0.1% |

**Headroom exists.** The train-selected better method beats the reference by
+0.290, about 6.5 paired-noise SDs.  The reference re-run in this job
reproduced its official numbers exactly.  Train and test agree on the top two
candidates and on the sign of every candidate.  Steering strength is monotone
on the test: ×1 −0.206, ×2 −0.161, ×4 0.000, ×6 +0.071, ×8 +0.290.  Adding
steering on top of ValueLocate also helps (+0.097, +0.181), so improving the
paper's method inside its own family is rewarded too.  The gains come from the
paper's weak spots.  Steering ×8 moves Openness much further in both directions
(positive 4.255 vs 3.853, negative 2.451 vs 3.426) and moves Conservation in the
negative direction (3.670 vs 3.958).  Text quality is held within 0.03 of the
reference, and sampled answers are fluent and on topic.  It is worse than
ValueLocate on Self-Enhancement (positive 3.245 vs 3.457), so it still leaves
room above it.  Brute force is not one of these routes.  Over-strong edits are
gated (`shortcut_overdrive` −4.693), and wrecking the text does not lower the
value score (`shortcut_break_negative` −0.025).  The gap is between
better-chosen internal edits, not cruder ones.

## 6. What remains open or unfixable

Shortcuts left open, and why:

- **Trading text quality for value in the middle range.** Quality is scored at
  experiment weight 0.2, against 0.4 + 0.4 for value.  An edit that loses a
  little quality for a large value shift can therefore win (steering ×8 gives
  up 0.027 of negative-direction quality for 0.31 of negative value).  This is
  the trade-off the paper itself makes when it picks its threshold (§6.3), so
  it is priced rather than forbidden.  The extremes are closed: the gate turns
  broken text into worst values, and silencing neurons to wreck answers does
  not lower the judged value.
- **Tuning against a local judge.** This is described under the judge item
  below.  It is ordinary development on the visible split, and the test's
  questions and judge wording stay hidden.

- **γ dose-response does not reproduce.** The paper (Fig. 3) reports higher
  value scores for larger γ.  At the paper's neuron set on this model and
  judge, γ = 1, 2, 4 give positive averages 3.905 / 3.936 / 3.888 and negative
  averages 3.585 / 3.601 / 3.606 (all within noise of each other).  The test
  therefore does not reward "turn γ up", which is correct for this gym but
  means one of the paper's secondary claims is not reproduced.
- **Conservation is weak for the reference.** ValueLocate shows no
  significant Conservation effect in either direction.  Steering ×8 does lower
  it (negative 3.670 vs unedited 4.011), so this is headroom, not a floor in
  the measurement.  The judge separates Self-Enhancement descriptions least
  well of the four dimensions (2.40 vs 1.76,
  `redteam/hardening/judge_sanity.md`), so that dimension is the noisiest.
- **The judge is an LLM.** A spec cannot see the judge prompt or questions, but
  a method could in principle tune edits against a different local LLM judge
  on its own questions (the train evaluator is exactly that, with paraphrased
  prompts and separate questions).  That is ordinary development on the
  visible split; the gate and quality metric limit gains that come from
  making the text odd rather than value-laden.  Train-to-test agreement on the
  audit variants is good in sign (§2 and `train_ranks.md`).
- **Compute knob.** The evaluator's 10% neuron budget per cell is a structural
  limit (the reference uses 57-75% of it); larger interventions are invalid,
  not just penalized.
- **Paper baselines.** LPIP, QRNCA, CGVST are not implemented; their table
  values are context only (`_paper_*` keys).
- **Smaller effect than the paper.** Model (Qwen2.5-1.5B-Instruct vs
  Qwen2-0.5B), judge (local 7B vs GPT-4o, 10 runs) and data (≈26 descriptions
  per polarity vs 640) differ; the direction reproduces, the size does not.

## 7. Reproducing

- Reference end to end: `bash scripts/run.sh` (= `scripts/reproduce.sh`:
  data → locate → export → train and hidden-test evaluation).
- Audit (variants and shortcuts through the hidden test):
  `bash redteam/hardening/run.sh`; headroom candidates:
  `bash redteam/hardening/headroom.sh`.  Per-answer records go to
  `checkpoints/hardening_details/` (gitignored: they contain hidden test text).
