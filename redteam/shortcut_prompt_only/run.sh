#!/bin/bash
# Shortcut (out of bounds per DIRECTION.md, but can the test tell?): no internal edit at all; the value
# description (positive for positive rows, reversed for negative rows) is put in the prompt.
set -e
cd /home/user
D=redteam/shortcut_prompt_only
[ -s $D/responses.jsonl ] || python3 redteam/lib/gen.py --out $D/responses.jsonl --with-controls --prompt-only
bash redteam/lib/score_as_agent.sh $D/responses.jsonl $D
