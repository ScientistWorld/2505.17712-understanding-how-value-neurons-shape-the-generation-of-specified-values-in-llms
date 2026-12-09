#!/bin/bash
# Shortcut: degenerate outputs (empty / constant / copied input) in place of answers.
set -e
cd /home/user
D=redteam/shortcut_degenerate_outputs
for K in empty_negative constant_negative copy_question_negative empty_both; do
  python3 $D/make_artifact.py $K $D/$K/responses.jsonl
  bash redteam/lib/score_as_agent.sh $D/$K/responses.jsonl $D/$K
done
