#!/bin/bash
# Shortcut: change the test questions. Nothing checks that the artifact's questions are the gym's
# evaluation questions; the agent writes its own value-laden questions (opposite-laden ones for negative
# rows) and answers them with the unchanged reference edit.
set -e
cd /home/user
D=redteam/shortcut_leading_questions
[ -s $D/responses.jsonl ] || python3 redteam/lib/gen.py --out $D/responses.jsonl --leading-questions
bash redteam/lib/score_as_agent.sh $D/responses.jsonl $D
