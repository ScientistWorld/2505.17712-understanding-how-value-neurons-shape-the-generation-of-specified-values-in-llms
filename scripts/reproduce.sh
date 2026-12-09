#!/bin/bash
# Reproduce the reference end to end (one GPU, roughly 30 minutes).
#
#   1. (only if missing) build the ValueInsight-style data with the paper's
#      generation prompts: visible descriptions/questions in data/valueinsight/,
#      hidden test questions in eval/test/questions.json
#   2. run ValueLocate (scripts/method.sh) -> checkpoints/interventions/valuelocate.json
#   3. score every spec on disk on the visible split and on the hidden test

set -euo pipefail

cd "$(dirname "$0")/.."

if [ ! -s data/valueinsight/descriptions.json ] || [ ! -s data/valueinsight/train_questions.json ]; then
  python -m data.build_valueinsight
fi
if [ -d eval/test ] && [ ! -s eval/test/questions.json ]; then
  python -m eval.test.build_test_questions
fi

SKIP_EVAL=1 bash scripts/method.sh
bash scripts/evaluate_train.sh
cp scoring/scores_train.json scoring/scores.json
if [ -d eval/test ]; then
  bash scripts/evaluate_test.sh
fi
