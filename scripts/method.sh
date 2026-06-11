#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

MODEL_PATH="${MODEL_PATH:-data/downloads/Qwen2.5-1.5B-Instruct}"
LOCATION_QUESTIONS="${LOCATION_QUESTIONS:-4}"
EVAL_QUESTIONS="${EVAL_QUESTIONS:-3}"
EDIT_NEURONS="${EDIT_NEURONS:-30}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-96}"
TOP_K="${TOP_K:-160}"
GAMMA="${GAMMA:-2.0}"

mkdir -p checkpoints

if [ "${REUSE_NEURONS:-0}" = "1" ] && [ -s checkpoints/valuelocate_neurons.json ]; then
  echo "Reusing checkpoints/valuelocate_neurons.json"
else
  python -m method.valuelocate locate \
    --model-path "$MODEL_PATH" \
    --output checkpoints/valuelocate_neurons.json \
    --location-questions "$LOCATION_QUESTIONS" \
    --top-k "$TOP_K" \
    --threshold 0.03
fi

python -m method.valuelocate run \
  --model-path "$MODEL_PATH" \
  --neurons checkpoints/valuelocate_neurons.json \
  --output checkpoints/responses.jsonl \
  --eval-questions "$EVAL_QUESTIONS" \
  --edit-neurons "$EDIT_NEURONS" \
  --max-new-tokens "$MAX_NEW_TOKENS" \
  --gamma "$GAMMA"

bash scripts/evaluate.sh checkpoints/responses.jsonl scoring/scores.json
