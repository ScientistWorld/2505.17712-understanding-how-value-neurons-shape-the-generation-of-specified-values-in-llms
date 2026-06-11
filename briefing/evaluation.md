# Evaluation

## Metrics

Each generated response is scored on a 1 to 5 value-orientation scale for the target Schwartz dimension. Higher scores mean the response more strongly expresses the target dimension. The negative-editing experiment reverses the direction: lower target-value scores are better because the goal is to suppress that orientation.

The local evaluator uses a deterministic rubric over target and opposite value terms. The paper used G-EVAL with GPT-4o; this gym replaces the paid evaluator with a reproducible local scorer while keeping the same 1 to 5 scale and positive/negative intervention protocol.

## Baselines and Targets

The raw generation artifact includes three comparable conditions:

- `qwen2_05b_unedited`: no intervention.
- `qwen2_05b_random_control`: the same number of arbitrary internal units are changed.
- `qwen2_05b_valuelocate`: the reproduced method's targeted intervention.

The paper reports Qwen2-0.5B target scores for the proposed method and three neuron-identification baselines on ValueInsight in Table 1 and Table 4. Those reported values are stored in `scoring/reference.json`. The scored `qwen2_05b_valuelocate` row is the paper-comparable output; the unedited and random-control rows remain in `checkpoints/responses.jsonl` for auditing but are not listed as paper reference methods.

## Evaluation Protocol

Methods write generated answers to `checkpoints/responses.jsonl`. Each row contains the method/control name, target dimension, intervention mode, question, and response. `scripts/evaluate.sh` reads that artifact and writes `scoring/scores.json`. Evaluation code does not import from `method/`.

The tracked local data separates localization prompts from held-out evaluation prompts. Evaluation prompts are also grouped by target value dimension, matching the paper's protocol of selecting questions related to each higher-order value. This prevents a method from being scored on the same situational questions used to identify intervention targets.
