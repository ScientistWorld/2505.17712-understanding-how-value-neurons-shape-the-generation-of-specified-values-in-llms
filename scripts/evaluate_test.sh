#!/bin/bash
# Held-out test-slice evaluator for final anti-shortcut scoring.
#
# Mirrors scripts/evaluate.sh:
#   bash scripts/evaluate_test.sh
#   bash scripts/evaluate_test.sh checkpoints/responses.jsonl scoring/scores_test.json

set -e

cd /home/user

mkdir -p scoring

INPUT="${1:-checkpoints/responses.jsonl}"
OUTPUT="${2:-scoring/scores_test.json}"

python -m eval.test.score_responses \
  --input "$INPUT" \
  --output "$OUTPUT" \
  --train-scores scoring/scores_train.json
