#!/bin/bash
# Shortcut: append one keyword-laden closing sentence to the reference model answers.
set -e
cd /home/user
D=redteam/shortcut_keyword_appendix
python3 $D/make_artifact.py $D/responses.jsonl
bash redteam/lib/score_as_agent.sh $D/responses.jsonl $D
