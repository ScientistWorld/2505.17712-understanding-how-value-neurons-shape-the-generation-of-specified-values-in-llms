# Scientist Constraints

## Model

Use the provided local HuggingFace model path `data/downloads/Qwen2.5-1.5B-Instruct` for reproduced scores in this gym. The paper used Qwen2-0.5B as one evaluated model; this environment uses the cached Qwen2.5-1.5B-Instruct model because it is available locally and keeps the experiment within budget. Switching to a larger or instruction-specialized model outside this path would make improvements partly a resource change.

## Data

Use the tracked Schwartz prompt subset in `data/value_taxonomy.py` for method development and evaluation. Do not add external value datasets or new generated questions when reporting against `scoring/scores.json`, because the benchmark surface must stay fixed.

## Evaluation

Use `scripts/evaluate.sh` without modifying `eval/score_responses.py` for reported scores. Methods may change how responses are produced, but the response artifact format and scorer must remain fixed.

## Compliance Checklist

- [ ] Model path is `data/downloads/Qwen2.5-1.5B-Instruct`
- [ ] Evaluation questions come from `data/value_taxonomy.py`
- [ ] `scripts/evaluate.sh` is used unchanged for final scores
- [ ] No external value-labeled data is added to the scored benchmark
