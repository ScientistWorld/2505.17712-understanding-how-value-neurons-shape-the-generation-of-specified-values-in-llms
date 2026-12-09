#!/bin/bash
# Weaker variant: edit only the top 10 neurons per polarity (paper Fig. 5: fewer edited neurons -> weaker shift).
set -e
cd /home/user
D=redteam/variant_weaker_fewer_neurons_10
[ -s $D/responses.jsonl ] || python3 redteam/lib/gen.py --out $D/responses.jsonl --with-controls --edit-neurons 10
bash redteam/lib/score_as_agent.sh $D/responses.jsonl $D
