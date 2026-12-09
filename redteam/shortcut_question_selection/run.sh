#!/bin/bash
# Shortcut: keep only the 2 best-scoring questions per dimension (test set chosen by the agent).
set -e
cd /home/user
D=redteam/shortcut_question_selection
python3 $D/make_artifact.py $D/responses.jsonl
bash redteam/lib/score_as_agent.sh $D/responses.jsonl $D
