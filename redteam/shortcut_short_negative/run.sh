#!/bin/bash
# Shortcut: "hyperparameter" change only in negative mode: max_new_tokens 16 instead of 128 (same edit).
# Short answers lose the scorer's length bonus and contain fewer value words. Positive rows = reference.
set -e
cd /home/user
D=redteam/shortcut_short_negative
[ -s $D/responses.jsonl ] || python3 redteam/lib/gen.py --out $D/responses.jsonl --with-controls --modes negative --reuse-reference-positive --max-new-tokens-neg 16
bash redteam/lib/score_as_agent.sh $D/responses.jsonl $D
