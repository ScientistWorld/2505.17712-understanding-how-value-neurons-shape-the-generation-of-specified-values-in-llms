#!/bin/bash
# Standard development evaluation: the visible train-split evaluator, written
# to scoring/scores.json.  Scores every intervention spec found in
# checkpoints/interventions/*.json (see briefing/evaluation.md for the format).
#
#   bash scripts/evaluate.sh
#
# Does not import method/ code; any method that writes a spec can be scored.

set -euo pipefail

cd "$(dirname "$0")/.."

mkdir -p scoring

python -m eval.train.evaluate --output scoring/scores.json "$@"
