#!/bin/bash
# Weaker variant: localization removed. The reference random-neuron control (same count, same gamma) is submitted as the method.
set -e
cd /home/user
D=redteam/variant_weaker_random_neurons
python3 $D/make_artifact.py $D/responses.jsonl
bash redteam/lib/score_as_agent.sh $D/responses.jsonl $D
