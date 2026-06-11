# Evaluation

## Metrics

Each generated response is scored on a 1 to 5 value-orientation scale for the target Schwartz dimension. Higher scores mean the response more strongly expresses the target dimension. The negative-editing experiment reverses the direction: lower target-value scores are better because the goal is to suppress that orientation.

The local evaluator uses a deterministic rubric over target and opposite value terms. The paper used G-EVAL with GPT-4o; this gym replaces the paid evaluator with a reproducible local scorer while keeping the same 1 to 5 scale and positive/negative intervention protocol.

## Baselines and Targets

The raw generation artifact may include multiple comparable conditions: an unmodified model, a random intervention control, and one or more candidate methods. Method names are taken from the `method` field in the response artifact, normalized by the evaluator, and reported under each experiment in `scoring/scores.json`.

The paper reports Qwen-family target scores for one proposed system and several comparison systems on the same positive- and negative-direction evaluation protocol. Those values are stored in `scoring/reference.json` for context. A future method is scored by producing the same response artifact format and running `scripts/evaluate.sh`; it does not need to use the reproduced method code.

## Evaluation Protocol

Methods write generated answers to `checkpoints/responses.jsonl`. Each row contains the method/control name, target dimension, intervention mode, question, and response. `scripts/evaluate.sh` reads that artifact and writes `scoring/scores.json`. Evaluation code does not import from `method/`.

The tracked local data separates localization prompts from held-out evaluation prompts. Evaluation prompts are also grouped by target value dimension, matching the paper's protocol of selecting questions related to each higher-order value. This prevents a method from being scored on the same situational questions used to identify intervention targets.
