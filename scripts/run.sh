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

rm -f checkpoints/valuelocate_neurons.json checkpoints/responses.jsonl scoring/scores.json

REUSE_NEURONS=0 \
LOCATION_QUESTIONS=8 \
EVAL_QUESTIONS=2 \
TOP_K=280 \
EDIT_NEURONS=80 \
GAMMA=2.0 \
MAX_NEW_TOKENS=128 \
bash scripts/method.sh
