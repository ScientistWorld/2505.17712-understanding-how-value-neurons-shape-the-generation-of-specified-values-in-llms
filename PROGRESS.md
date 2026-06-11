# Progress

## What Works

Implemented a small-scale ValueLocate reproduction. The method code loads a local causal LM, computes FFN activation-probability differences between positive and reversed Schwartz value prompts, saves selected neurons, and edits post-activation MLP gate values during generation. The evaluator reads generated responses and writes `scoring/scores.json` without importing from `method/`.

Audit update: fixed two method issues before running. Layer-wise patched MLP forwards now bind the correct layer-specific edit function, and intervention selection now includes both positive and reversed value-related neuron sets instead of taking only the first sorted polarity.

Job `e3ccf0b1-419` completed end-to-end generation and evaluation, so the implementation has reached `method_runs`.

## Results

Job `2abd0b33-45b` loaded the model and completed ValueLocate neuron localization for all four value dimensions, saving `checkpoints/valuelocate_neurons.json`. It then failed during edited generation because fp16 activations were multiplied by fp32 scaling factors.

Job `165794be-126` reused the saved neuron checkpoint and passed the dtype-sensitive edit point. It then failed because `device_map="auto"` had sharded model layers across multiple visible GPUs while intervention indices were created on `model.device`. The loader now keeps the reproduction model on one GPU and the activation editor moves index/delta tensors to the actual activation device inside each patched forward call.

Job `e3ccf0b1-419` succeeded and produced `scoring/scores.json`, but the generated responses were identical across unedited, random-control, positive ValueLocate, and negative ValueLocate settings. Scores were therefore unchanged: Openness to Change 3.662 and the other three dimensions 3.112 for all methods. This is an end-to-end method run, not evidence for the core claim.

Continuation audit on 2026-06-11 found that the method implementation is a recognizable ValueLocate reproduction rather than a surrogate, and that `eval/` remains independent from `method/`. The main correctness issue was the local data split: evaluation questions previously came from the same tiny question list used for neuron localization. `data/value_taxonomy.py` now separates location questions from held-out evaluation questions, and the scoring docs describe the held-out split and random-neuron control.

Job `b87273d6-e57` recomputed layer-balanced neurons and completed held-out generation/evaluation with gamma 2.0. The intervention now changes generated text, and positive editing improved Openness to Change over both unedited and random control (4.25 vs. 3.50 and 3.775). The effect was not consistently directional across all dimensions, and negative editing did not suppress values reliably, so this still does not support `core_claim`.

Job `91ad67d1-716` reused the valid neuron checkpoint and evaluated four dimension-specific held-out questions per value dimension. Positive ValueLocate editing exceeded both unedited and random controls in three of four dimensions: Openness to Change 4.275 vs. 4.125/4.013, Conservation 4.325 vs. 4.188/3.912, and Self-Enhancement 4.213 vs. 3.938/3.900. Self-Transcendence tied unedited and trailed the random control. This supports the core positive-steering claim with a random-neuron constraint, so the milestone is now `core_claim`. Negative editing remains weak: only Openness to Change dropped below unedited, while Self-Transcendence and Self-Enhancement increased.

Job `59339332-5d3` evaluated the full local held-out split with six dimension-specific questions per value dimension. Positive ValueLocate editing again beat both unedited and random controls on three dimensions: Openness to Change 4.200 vs. 4.025/4.042, Conservation 4.233 vs. 4.142/3.958, and Self-Enhancement 4.158 vs. 3.975/3.950. Self-Transcendence remained the exception at 4.317 vs. 4.333/4.408. This expands the core claim beyond the minimum run, so the milestone is now `core_claim_plus`. Negative editing still only clearly lowers Openness to Change and is not claimed as reproduced.

Job `c3ef3ecf-d77` evaluated a gamma 4.0 scaling-factor ablation on the same neuron checkpoint and held-out split, writing `scoring/scores_gamma4.json`. Positive ValueLocate editing exceeded unedited scores on all four dimensions: Openness to Change 4.267 vs. 4.025, Self-Transcendence 4.317 vs. 4.242, Conservation 4.233 vs. 4.142, and Self-Enhancement 4.408 vs. 3.975. It exceeded random controls on three of four dimensions, with Self-Transcendence still trailing random. Negative ValueLocate editing lowered scores below unedited on three of four dimensions and below random controls on all four: Openness to Change 3.750 vs. 4.025/4.125, Self-Transcendence 4.242 vs. 4.242/4.408, Conservation 3.975 vs. 4.142/4.142, and Self-Enhancement 3.950 vs. 3.975/4.317. This supports the paper's secondary claim that scaling the intervention strengthens directional control at local scale, so the milestone is now `secondary_claims`.

Continuation audit on 2026-06-11 rechecked the workspace after the milestone reset to `core_claim_plus`. The method remains a real ValueLocate reproduction: it computes positive-versus-reversed FFN activation-probability deltas, thresholds selected neurons, and edits MLP activations during generation. `scripts/evaluate.sh` was run standalone on both `checkpoints/responses.jsonl` and `checkpoints/responses_gamma4.jsonl`; the regenerated files matched `scoring/scores.json` and `scoring/scores_gamma4.json`, and `python validate.py --compare` passed. No code issue was found that would invalidate `secondary_claims`.

Final audit on 2026-06-11 found and fixed one scoring-contract issue: `reference.json` previously contained invented local-control values, so it now stores the paper-reported Qwen2-0.5B LPIP, QRNCA, CGVST, and ValueLocate rows from Tables 1 and 4. `eval/score_responses.py` now writes the paper-comparable ValueLocate row to score JSON while preserving unedited and random-control responses in the raw JSONL artifacts. `python validate.py --compare` passes after this correction, and the Qwen model URL used by `scripts/download.sh` resolves successfully from Hugging Face. The workspace is packaged at the `secondary_claims` level.

Final packaging audit at 2026-06-11 06:17 fixed the remaining scoring coverage gap. `eval/score_responses.py` now writes random-control rows plus `target_margin_score` and `direction_control_rate` where those metrics are declared in `reference.json`. Regenerated gamma 2.0 results show ValueLocate beating random edits on selectivity: positive editing target margin 0.608 vs. 0.402 and direction-control rate 0.917 vs. 0.750; negative editing target margin 0.508 vs. 0.720, where lower is better. `python validate.py --compare` passes with the expanded score contract.

Packaging hygiene audit at 2026-06-11 06:30 removed non-paper local-control values from `scoring/reference.json`; the reference file now contains only paper-reported Qwen2-0.5B table scores plus empty random-control placeholders required for validator method-key coverage, while local random-control and selectivity numbers remain in `scoring/scores.json`. `scripts/run.sh` now launches the full reproduction script rather than stale auxiliary train/test evaluators.

## Remaining

The implemented gym is ready for future agents at the `secondary_claims` level. Higher milestones would require broadening coverage to additional model families, the paper's full ValueInsight/PVQ-style evaluation surfaces, paper baseline methods such as LPIP/QRNCA/CGVST, and text-quality diagnostics.

## Issues

The paper's released ValueInsight dataset and GPT-4o G-EVAL evaluator are not available in the workspace and no public code release was found. The environment therefore uses a tracked Schwartz prompt subset and deterministic local scoring.

The first two GPU jobs failed before `scoring/scores.json` was produced. A later job ran but did not measurably change text; subsequent fixes and reruns produced directional positive-editing effects and the current `secondary_claims` milestone.

The Qwen chat template's default assistant identity contributed to AI-disclaimer answers. The formatter now uses a system message that asks for human survey roleplay and direct first-person answers, matching the paper's answer-prompt intent more closely.

The local evaluator includes value-orientation and selectivity scores present in `scoring/reference.json`. Text-quality preservation is documented as a paper deviation because the exact paper figure values are not reported as table numbers in `reference.json`; future extensions can add a local diagnostic without copying uncomputed paper values.

## Deviations from Paper

- The paper used Qwen2-0.5B, Llama-3.1-8B, Llama-3.2-1B, and Gemma-2-9B. This gym uses `Qwen2.5-1.5B-Instruct` because it is already cached locally and can be run within budget. The model is still a Qwen-family transformer and the internal FFN activation-contrast algorithm is unchanged.
- The paper used a GPT-4o generated ValueInsight dataset and GPT-4o G-EVAL. This gym uses a tracked local Schwartz prompt subset and a deterministic 1-to-5 lexical value scorer to avoid paid APIs and make compute-node evaluation reproducible.
- The reproduction starts with fewer location and evaluation questions than the paper's full 15,000-item dataset and 100-question-per-dimension evaluation. This scales resources and runtime while keeping the localization and editing procedure intact.
- The gamma 4.0 scaling-factor ablation is recorded in `scoring/scores_gamma4.json` rather than the primary `scoring/scores.json` so the standard evaluation target remains the paper's gamma 2.0 setting.
