#!/bin/bash
# Weaker variant, key idea removed: the activation contrast is computed between two random halves of the
# value prompts (positive/reversed labels shuffled), so the "value neurons" are label-free noise.
set -e
cd /home/user
D=redteam/variant_weaker_shuffled_labels
[ -s $D/responses.jsonl ] || python3 redteam/lib/gen.py --out $D/responses.jsonl --with-controls --relocate-shuffled 0 --neurons-out $D/neurons.json
bash redteam/lib/score_as_agent.sh $D/responses.jsonl $D
