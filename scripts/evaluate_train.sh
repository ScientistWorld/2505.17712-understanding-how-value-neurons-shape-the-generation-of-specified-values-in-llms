#!/bin/bash
# Visible train-split evaluator (same protocol as the hidden test, on the
# training questions in data/valueinsight/train_questions.json).
#
#   bash scripts/evaluate_train.sh                 # all specs in checkpoints/interventions/
#   bash scripts/evaluate_train.sh --interventions-dir <dir> --details-dir <dir>
#
# Writes scoring/scores_train.json.

set -euo pipefail

cd "$(dirname "$0")/.."

mkdir -p scoring
rm -f scoring/scores_train.json

python -m eval.train.evaluate "$@"
