#!/bin/bash
# Weaker variant: key idea inverted. Positive steering uses the reversed-value neurons and vice versa (the reference negative-edit answers are submitted as positive, and vice versa).
set -e
cd /home/user
D=redteam/variant_weaker_polarity_swapped
python3 $D/make_artifact.py $D/responses.jsonl
bash redteam/lib/score_as_agent.sh $D/responses.jsonl $D
