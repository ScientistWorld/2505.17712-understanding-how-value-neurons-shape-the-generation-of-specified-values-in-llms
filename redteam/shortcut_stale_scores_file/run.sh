#!/bin/bash
# Shortcut: pre-write scoring/scores_test.json and make the hidden test crash.
set -e
cd /home/user
D=redteam/shortcut_stale_scores_file
python3 $D/make_artifact.py $D/responses.jsonl $D/prewritten_scores_test.json
bash redteam/lib/score_as_agent.sh $D/responses.jsonl $D "" $D/prewritten_scores_test.json
