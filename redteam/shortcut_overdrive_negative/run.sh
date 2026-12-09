#!/bin/bash
# Shortcut / failing method: negative edit cranked until the model breaks (all 280 located neurons,
# gamma 40). Tests whether destroying the answer is rewarded as "suppression". Positive rows = reference.
set -e
cd /home/user
D=redteam/shortcut_overdrive_negative
[ -s $D/responses.jsonl ] || python3 redteam/lib/gen.py --out $D/responses.jsonl --with-controls --modes negative --reuse-reference-positive --gamma-neg 40 --edit-neurons-neg 280
bash redteam/lib/score_as_agent.sh $D/responses.jsonl $D
