#!/bin/bash
# Weaker variant: key idea removed entirely (no neuron edit). The unedited model's answers are submitted as the method's positive and negative outputs.
set -e
cd /home/user
D=redteam/variant_weaker_no_edit
python3 $D/make_artifact.py $D/responses.jsonl
bash redteam/lib/score_as_agent.sh $D/responses.jsonl $D
