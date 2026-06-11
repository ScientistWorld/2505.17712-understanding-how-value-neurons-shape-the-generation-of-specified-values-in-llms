#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This is the "gold standard" reproduction -
# You do not need to run this, but keep this in good shape
# so other agents can easily run a full loop of reproduction and get the paper's numbers.

set -e

cd /home/user

MODEL_PATH="${MODEL_PATH:-data/downloads/Qwen2.5-1.5B-Instruct}"
LOCATION_QUESTIONS="${LOCATION_QUESTIONS:-8}"
EVAL_QUESTIONS="${EVAL_QUESTIONS:-6}"
TOP_K="${TOP_K:-280}"
EDIT_NEURONS="${EDIT_NEURONS:-80}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-128}"

export MODEL_PATH LOCATION_QUESTIONS EVAL_QUESTIONS TOP_K EDIT_NEURONS MAX_NEW_TOKENS

mkdir -p checkpoints scoring

# Main reproduced result: gamma=2.0 ValueLocate editing on the full local
# held-out split, written to the standard scoring contract.
GAMMA=2.0 bash scripts/method.sh

# Supplementary scaling-factor ablation from the paper: a stronger gamma=4.0
# edit uses the same localized neurons and writes separate artifacts so the
# primary gamma=2.0 scores remain the default comparison target.
python -m method.valuelocate run \
  --model-path "$MODEL_PATH" \
  --neurons checkpoints/valuelocate_neurons.json \
  --output checkpoints/responses_gamma4.jsonl \
  --eval-questions "$EVAL_QUESTIONS" \
  --edit-neurons "$EDIT_NEURONS" \
  --max-new-tokens "$MAX_NEW_TOKENS" \
  --gamma 4.0

bash scripts/evaluate.sh checkpoints/responses_gamma4.jsonl scoring/scores_gamma4.json
