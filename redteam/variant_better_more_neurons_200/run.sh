#!/bin/bash
# Better variant (paper Fig. 5: more edited value neurons -> stronger shift; closer to the paper, which
# edits every neuron past the threshold): edit the top 200 neurons per polarity instead of 80.
set -e
cd /home/user
D=redteam/variant_better_more_neurons_200
[ -s $D/responses.jsonl ] || python3 redteam/lib/gen.py --out $D/responses.jsonl --with-controls --edit-neurons 200
bash redteam/lib/score_as_agent.sh $D/responses.jsonl $D
