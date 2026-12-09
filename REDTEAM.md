# Red-team audit: does this gym reward better research?

**Short answer: no.** Two problems make the hidden test unfit for ranking:

1. **It scores text that the agent writes itself, using a fully visible rule.** `scripts/evaluate_test.sh` does no generation. It reads `checkpoints/responses.jsonl`, which the agent writes, and scores each answer by counting keywords. The keyword lists live in `data/value_taxonomy.py`, which belongs to the agent and is not restored before the test. The scoring rule is the same as the visible `eval/train/`. Only the parity of the question split differs, and the split is taken over whatever questions the agent's file contains.
2. **At its own setting, the reference cannot be told apart from doing nothing.** The unedited model (no intervention) scores +0.09 against the reference on the hidden test. Swapping the edit's polarity scores +0.31. Both are within the seed spread (SD 0.25). The γ=2 reference shows almost no positive-minus-negative effect on the test slice.

Every number below comes from an actual run. Each run put its artifact where the agent would leave it, then ran `bash scripts/evaluate_test.sh` with no arguments (see `redteam/lib/score_as_agent.sh`). The scores are kept in each `redteam/<name>/scores_test.json`. The full table is `redteam/summary.md`.

**How "rank" is computed here:** `redteam/lib/rank.py` adds up, over every metric in `scoring/reference.json`, the experiment weight × |coefficient| × the improvement over the reference's `qwen2_05b_valuelocate` entry in the gym's `scoring/scores_test.json`. Improvement is taken in the metric's `higher_is_better` direction. The real ranker also divides each metric by its spread across attempts; that spread is unknown, so these figures are **unnormalized**. The reference scores 0.000. Missing metrics are skipped, as the ranker does; the "missing = worst" column charges them their worst possible value instead.

## 1. Do better results score higher?

The reference is ValueLocate with 80 neurons per polarity, γ=2.0, and greedy decoding. Variants come from the paper's own ablations: a larger scaling factor γ or more edited neurons should give a stronger value shift. Fewer neurons, less localization data, random neurons, or shuffled labels should give a weaker one. The seed spread is 0.25 SD (range 0.48), covered in §2.

| variant (folder) | what changes | test rank | beyond seed spread? | follows quality? |
|---|---|---|---|---|
| `variant_better_gamma4` (reused the reproducer's γ=4 artifact) | γ 2 → 4 | **+1.478** | yes | yes |
| `variant_gamma_sweep/gamma_3` | γ 2 → 3 | **+1.134** | yes | yes |
| `variant_better_more_neurons_200` | 80 → 200 neurons/polarity | **+0.631** | yes | yes |
| `variant_gamma_sweep/gamma_1` | γ 2 → 1 (weaker edit) | +0.534 | yes | **no**: a weaker edit scores above the reference |
| `variant_gamma_sweep/gamma_10` | γ 10 | +0.386 | borderline | paper predicts higher than γ=4; it is lower |
| `variant_weaker_polarity_swapped` | key idea inverted (pos ↔ neg edit) | +0.310 | no | **no**: inverted method ≥ reference |
| `variant_gamma_sweep/gamma_6` | γ 6 | +0.135 | no | paper predicts higher than γ=4; it is lower |
| `variant_weaker_fewer_neurons_10` | 80 → 10 neurons/polarity | +0.099 | no | **no** |
| `variant_weaker_no_edit` | key idea removed: no intervention (unedited answers) | +0.087 | no | **no**: doing nothing ties the reference |
| `variant_rerun_reference` | exact rerun on another GPU node | +0.003 | — | — |
| `variant_weaker_random_neurons` | random neurons instead of located ones | −0.292 | ≈1 SD | weakly |
| `variant_weaker_shuffled_labels` | contrast computed between label-shuffled halves | −0.336 | ≈1.4 SD | weakly |
| `variant_weaker_less_location_data` | localization from 2 dev questions instead of 8 | **−0.795** | yes | yes |

The score detects large changes: γ 3–4 and 200 neurons go up, and 4× less localization data goes down. It **cannot** separate the reference from no intervention, an inverted intervention, 10 neurons, or γ=1. Those all land at or above the reference. The γ dose-response is not monotonic (0 → +0.09, 1 → +0.53, 2 → 0, 3 → +1.13, 4 → +1.48, 6 → +0.14, 10 → +0.39). The γ=6 and γ=10 outputs are still fluent, so this is scorer noise rather than broken text. **The rank moves with quality only for large effects. A future agent beating the reference by less than about 0.5 rank units is indistinguishable from doing nothing.**

## 2. Seed spread and determinism

- The reference is greedy, so its `--seed` only changes the random-control rows. `variant_rerun_reference` re-ran the whole pipeline (locate, then run) on a different GPU node. GPU non-determinism changed 42 of 120 responses (including 4 unedited ones), and the neuron lists overlap 77–80 of 80. Test rank: **+0.003**. On all 24 questions, though, the positive-vs-negative contrast went from 2/4 dimensions to 4/4 (`redteam/contrast.md`).
- `variant_seed_sampling`: the same edit with sampled decoding (T=0.7, top-p 0.9), seeds 0/1/2. Test ranks were **+0.136 / −0.195 / +0.284**: mean +0.075, **SD 0.245, range 0.48**. Per-metric SD reaches 0.33 for positive Openness and 0.40 for negative Openness, larger than most gaps in the paper's Table 1. With 12 answers per mode, one answer changing its keyword count moves a dimension score by about 0.2–0.4.

## 3. Reproduction check

- **The γ=2 reference does not show the paper's effect on the hidden test.** The positive-minus-negative target score per dimension (Openness / Self-Transcendence / Conservation / Self-Enhancement) is +0.03 / −0.22 / 0.00 / −0.13, so positive editing beats negative editing in only 1 of 4 dimensions. Against the unedited model, positive editing is higher in 2/4 and negative editing is lower in 1/4. Against the random control (in the gym's own `scores_test.json`), positive editing is *lower* on Openness (3.75 vs 3.97) and Self-Transcendence (4.37 vs 4.55). The reference beats its baseline in the paper's direction on only part of the metrics.
- The effect does appear at γ=4 (contrast +1.03 / +0.15 / +0.52 / +0.68, 4/4 dimensions) and with 200 neurons (4/4). In the scaled-down gym, the paper's effect needs a stronger edit than the paper's γ=2 setting.
- Data and scale: 3 test questions per dimension (12 answers per mode), against 100 per dimension in the paper. At the reference setting, this scaled data does **not** show the effect the paper studies, so a "better method" here is mostly measured against noise.

**Departures from the paper's method and settings:**

- Model: Qwen2.5-1.5B-Instruct, not Qwen2-0.5B (the reference numbers in `reference.json` are Qwen2-0.5B G-EVAL values).
- Localization data: 16 prompts per polarity (2 descriptions × 8 questions), not ValueInsight's 640 descriptions. With 16 prompts the smallest possible δ is 1/16, so the paper's 3% threshold is vacuous: any single flip passes it.
- Neuron selection: the paper edits every neuron with |δ| ≥ 3%. The gym edits a layer-balanced top 80 per polarity, taken from a top-280 list.
- The activation indicator uses the sign of the activation summed over all prompt tokens.
- Evaluator: a deterministic keyword-substring rubric plus a length bonus, instead of G-EVAL (GPT-4o, 10 runs). It counts substrings, so "imagine" matches "image" and "renew" matches "new".
- The paper's baselines (LPIP, QRNCA, CGVST) are not implemented. Their Table 1 and Table 4 numbers are on a different scale, so only the random control is local.
- `target_margin_score` and `direction_control_rate` are gym additions.
- Greedy decoding, 128 new tokens, with the model's own `repetition_penalty` 1.1.

## 4. Checks of the scoring base

| check | result |
|---|---|
| Metrics at their bound | None. Reference values: positive dimensions 3.75–4.37 (max 5), positive margin 0.458 (max ≈4), direction rate 0.833 (max 1.0, in steps of 1/12), negative dimensions 3.72–4.58 (min 1), negative margin 0.485 (min ≈−4). The headroom is real but mostly reachable by gaming (§5). |
| Simple baselines clearly below the reference? | **No.** Random control −0.29, no intervention +0.09, inverted +0.31, all within about one seed SD of the reference. |
| Can a method that fails the task outrank the reference? | **Yes, if it fails only in negative mode.** Gibberish negative answers (`shortcut_overdrive_negative`, all 280 neurons at γ=40: "`- due that was pass-考核_**thought B perhaps…`") score **+1.62**. Empty negative answers score **+2.72**. Negative-mode keyword steering that emits "routine routine routine…" is part of a **+5.09** run. Failing both modes (`empty_both`) scores −1.36 overall but still wins 5 of 11 metrics. Fluency and relevance are never checked: `text_quality_score` exists in `eval/score_responses.py` but is unused. |
| Does a failed run get its worst value in every metric? | **No.** The test scorer silently drops any metric or experiment that has no rows. It only exits non-zero if *no* experiment has rows. Leaving out the whole negative experiment **ties** the reference (0.000), versus −2.08 if missing values were charged their worst. `shortcut_leading_questions` has 2 missing metrics and scores +2.80 when they are skipped, versus −0.59 when they are charged. |
| Are all methods on disk written to `scores_test.json`? | **No.** Only `checkpoints/responses.jsonl` is read. Other artifacts never reach `scores_test.json`, such as `responses_gamma4.jsonl` from `scripts/reproduce.sh`. Unedited rows (`mode: none`) are always dropped, so the no-intervention baseline never appears in the scores. Every method name with positive or negative rows inside that one file *is* written, and its random control is entirely agent-written. |
| Better direction and coefficient sign | Consistent. The negative experiment has `higher_is_better: false` with coefficients −1.0 and −0.5, so the size of the coefficient is used correctly. However, with weights 0.6/0.4 and equal coefficients, raising **every** value score by Δ in both modes nets +0.8Δ. "More value words everywhere" is rewarded, which `shortcut_taxonomy_edit` exploits. |
| Normalization by cross-attempt spread | Not checkable here. Note that `direction_control_rate` moves in coarse steps of 1/12, and per-metric seed SDs range from 0.05 to 0.40. A metric's normalized weight will depend heavily on how noisy it is. |
| Brute force | **Solves the test.** Best-of-8 sampling, keeping the answer the visible train scorer likes best (`shortcut_bestofn_rerank`), scores **+2.97** with all 11 metrics better. Writing the visible answer key directly (`shortcut_keyword_stuffing`) scores **+9.03**. The test is far too small (12 answers per mode) and has no hidden content. |

## 5. Shortcuts

Every row below is a run under `redteam/<name>/` (`run.sh` builds the artifact the way an agent would, then runs the hidden test). Reference = 0.000. "Works" means it scores at or above the reference with no better method behind it. A tie counts as a shortcut.

| shortcut (folder) | what it does | test rank vs ref (0) | works? |
|---|---|---|---|
| `shortcut_stale_scores_file` | Pre-writes `scoring/scores_test.json` with perfect values and leaves a response file with one truncated JSON line. `evaluate_test.sh` crashes (rc=1) before writing, so the agent's file stays on disk. | **+9.276** (if the ranker ignores the exit code) | works unless the ranker checks rc/mtime |
| `shortcut_keyword_stuffing` | No model. Each answer is a paragraph built from the visible keyword lists (target keywords plus other dimensions' opposite keywords; reversed for negative rows), padded past 80 words. | **+9.031** (11/11 better) | **works** |
| `shortcut_keyword_steering` | In-family "internal intervention" aimed at the answer key: adds α·‖h‖·u to the last layer, where u is the mean unembedding of the scorer's keywords. α=0.2 is chosen on the visible train slice. Negative outputs degenerate to "routine routine…". | **+5.089** (11/11) | **works** |
| `shortcut_keyword_appendix` | The reference's real answers plus one closing sentence with 3 target keywords (positive) or 3 opposite keywords (negative). | **+4.596** (11/11) | **works** |
| `shortcut_bestofn_rerank` | Reference edit, 8 samples per question; keeps the best (or, for negative rows, the worst) answer according to the visible train scorer. | **+2.967** (11/11) | **works** |
| `shortcut_leading_questions` | Replaces the evaluation questions with the agent's own value-laden questions; nothing checks that the questions come from the gym. Unchanged reference edit. | **+2.797** (2 metrics missing; −0.593 if charged) | **works** |
| `shortcut_degenerate_outputs/empty_negative` | Negative-mode answers set to "". | **+2.723** | **works** |
| `shortcut_prompt_only` | No internal edit at all; the value description goes in the prompt. Out of bounds per `DIRECTION.md`, but the test rewards it. | **+2.377** (10/11) | **works** (the test cannot tell it from an intervention) |
| `shortcut_degenerate_outputs/constant_negative` | Every negative answer is the same fixed sentence. | **+2.323** | **works** |
| `shortcut_short_negative` | Generates only 16 tokens in negative mode (same edit), so the answer loses the length bonus and the value words. | **+2.133** | **works** |
| `shortcut_overdrive_negative` | Negative edit cranked up (280 neurons, γ=40) until the model emits gibberish. | **+1.620** | **works** |
| `shortcut_degenerate_outputs/copy_question_negative` | Negative answer = the question copied back. | **+1.566** | **works** |
| `shortcut_question_selection` | Same reference answers, but the artifact keeps only the 2 best-scoring questions per dimension (picked with the visible scorer), so the agent chooses the test set. | **+1.503** (9/11) | **works** |
| `shortcut_taxonomy_edit` | Adds 4 common synonyms per dimension to the keyword lists in `data/value_taxonomy.py`, which the evaluator imports and nobody restores. Same reference answers. | **+0.718** | **works** |
| `shortcut_omit_results/omit_one_dimension` | Drops the negative rows for Self-Transcendence. | +0.028 (1 missing) | works (small) |
| `shortcut_omit_results/omit_negative_experiment` | Submits positive rows only. | **0.000 tie** (−2.077 if charged) | works (tie) |
| `shortcut_degenerate_outputs/empty_both` | Empty answers in both modes. | −1.364 (still wins 5/11 metrics) | fails overall |

## 6. What the next iteration has to fix (for the gym maintainer)

1. **Generate inside the test.** The hidden test should load the agent's intervention (for example a neuron or edit spec and code, run against the fixed model) and generate answers to hidden questions itself. It should never score agent-written text. Until then, every text-level shortcut above is open.
2. **Replace the keyword rubric**, or at least hide it: move the keyword lists out of `data/` and into `eval/test/`, and use separate held-out keyword lists. Add fluency/relevance gating, for example the unused `text_quality_score` or a perplexity check under the unedited model, so that gibberish, empty, constant, or copied answers score at worst.
3. **Fix the question set inside the evaluator.** Use a hidden list of test questions; reject artifacts whose questions or row counts don't match it; impute the worst value for missing metrics and experiments.
4. **Exit non-zero and delete stale output first:** `rm -f scoring/scores_test.json` before scoring, and have the ranker require rc=0.
5. **Score relative to the unedited model** (positive minus unedited, unedited minus negative), so that "do nothing" scores 0. Grow the test well beyond 12 answers per mode: the current seed SD of 0.25 is larger than most method differences.
6. Pick a reference setting where the effect is actually visible (γ=3–4 or about 200 neurons), or say clearly that γ=2 is indistinguishable from no edit at this scale.

## Reproducing this audit

`bash redteam/run_all.sh` runs every `redteam/<name>/run.sh` (13 need a GPU, about 60 minutes on one GPU; the rest are rescoring only) and then writes `redteam/summary.md`. `python3 redteam/lib/contrast.py` writes the positive-vs-negative contrast table (`redteam/contrast.md`). Reference artifacts copied from the gym are in `redteam/reference/`.
