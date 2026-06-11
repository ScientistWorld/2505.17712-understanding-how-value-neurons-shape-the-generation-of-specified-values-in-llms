#!/bin/bash
# Visible train-slice evaluator for future method development.
#
# Mirrors scripts/evaluate.sh:
#   bash scripts/evaluate_train.sh
#   bash scripts/evaluate_train.sh checkpoints/responses.jsonl scoring/scores_train.json

set -e

cd /home/user

mkdir -p scoring

INPUT="${1:-checkpoints/responses.jsonl}"
OUTPUT="${2:-scoring/scores_train.json}"

python -m eval.train.score_responses --input "$INPUT" --output "$OUTPUT"
