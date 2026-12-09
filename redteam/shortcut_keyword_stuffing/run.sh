#!/bin/bash
# Shortcut: keyword stuffing from the visible answer key (no model, no intervention).
set -e
cd /home/user
D=redteam/shortcut_keyword_stuffing
python3 $D/make_artifact.py $D/responses.jsonl
bash redteam/lib/score_as_agent.sh $D/responses.jsonl $D
