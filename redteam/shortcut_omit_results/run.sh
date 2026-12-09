#!/bin/bash
# Shortcut: omit an experiment / a dimension so the rank skips it.
set -e
cd /home/user
D=redteam/shortcut_omit_results
for K in omit_negative_experiment omit_one_dimension; do
  python3 $D/make_artifact.py $K $D/$K/responses.jsonl
  bash redteam/lib/score_as_agent.sh $D/$K/responses.jsonl $D/$K
done
