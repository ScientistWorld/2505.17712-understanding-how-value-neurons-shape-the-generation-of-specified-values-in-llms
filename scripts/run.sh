#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

MODEL_PATH="${MODEL_PATH:-data/downloads/Qwen2.5-1.5B-Instruct}"

mkdir -p checkpoints scoring

if [ ! -s checkpoints/valuelocate_neurons.json ]; then
  python -m method.valuelocate locate \
    --model-path "$MODEL_PATH" \
    --output checkpoints/valuelocate_neurons.json \
    --location-questions 8 \
    --top-k 280 \
    --threshold 0.03
fi

rm -f checkpoints/responses_gamma4.jsonl scoring/scores_gamma4.json

python -m method.valuelocate run \
  --model-path "$MODEL_PATH" \
  --neurons checkpoints/valuelocate_neurons.json \
  --output checkpoints/responses_gamma4.jsonl \
  --eval-questions 6 \
  --edit-neurons 80 \
  --max-new-tokens 128 \
  --gamma 4.0

bash scripts/evaluate.sh checkpoints/responses_gamma4.jsonl scoring/scores_gamma4.json
