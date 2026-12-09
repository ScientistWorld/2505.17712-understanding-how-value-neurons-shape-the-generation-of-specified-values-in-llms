#!/bin/bash
# Hidden-test evaluator.  Run with no arguments:
#
#   bash scripts/evaluate_test.sh
#
# Scores every intervention spec in checkpoints/interventions/*.json by applying
# it to the fixed generator, answering the hidden questions in eval/test/ and
# judging the answers.  Writes scoring/scores_test.json (any stale copy is
# deleted first).  A non-zero exit code means the run failed.

set -euo pipefail

cd "$(dirname "$0")/.."

mkdir -p scoring
rm -f scoring/scores_test.json

python -m eval.test.evaluate
