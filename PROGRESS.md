# Progress

## What Works

Implemented a small-scale ValueLocate reproduction. The method code loads a local causal LM, computes FFN activation-probability differences between positive and reversed Schwartz value prompts, saves selected neurons, and edits post-activation MLP gate values during generation. The evaluator reads generated responses and writes `scoring/scores.json` without importing from `method/`.

Audit update: fixed two method issues before running. Layer-wise patched MLP forwards now bind the correct layer-specific edit function, and intervention selection now includes both positive and reversed value-related neuron sets instead of taking only the first sorted polarity.

## Results

Job `2abd0b33-45b` loaded the model and completed ValueLocate neuron localization for all four value dimensions, saving `checkpoints/valuelocate_neurons.json`. It then failed during edited generation because fp16 activations were multiplied by fp32 scaling factors.

Job `165794be-126` reused the saved neuron checkpoint and passed the dtype-sensitive edit point. It then failed because `device_map="auto"` had sharded model layers across multiple visible GPUs while intervention indices were created on `model.device`. The loader now keeps the reproduction model on one GPU and the activation editor moves index/delta tensors to the actual activation device inside each patched forward call.

## Remaining

Run the submitted GPU test job to verify model loading, generation, and scoring end to end using the saved neuron artifact. If successful, inspect scores and iterate on prompt count, edited-neuron count, or gamma if the directional effect is weak.

## Issues

The paper's released ValueInsight dataset and GPT-4o G-EVAL evaluator are not available in the workspace and no public code release was found. The environment therefore uses a tracked Schwartz prompt subset and deterministic local scoring.

The first two GPU jobs failed before `scoring/scores.json` was produced. No milestone above `none` is claimed yet.

## Deviations from Paper

- The paper used Qwen2-0.5B, Llama-3.1-8B, Llama-3.2-1B, and Gemma-2-9B. This gym uses `Qwen2.5-1.5B-Instruct` because it is already cached locally and can be run within budget. The model is still a Qwen-family transformer and the internal FFN activation-contrast algorithm is unchanged.
- The paper used a GPT-4o generated ValueInsight dataset and GPT-4o G-EVAL. This gym uses a tracked local Schwartz prompt subset and a deterministic 1-to-5 lexical value scorer to avoid paid APIs and make compute-node evaluation reproducible.
- The reproduction starts with fewer location and evaluation questions than the paper's full 15,000-item dataset and 100-question-per-dimension evaluation. This scales resources and runtime while keeping the localization and editing procedure intact.
