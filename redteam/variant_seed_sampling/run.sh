#!/bin/bash
# Seed spread of the reference method: same neurons/edit (80 neurons, gamma 2.0), sampled decoding
# (temperature 0.7, top-p 0.9) with seeds 0,1,2. The greedy reference is deterministic, so sampling
# is the only source of run-to-run variation.
set -e
cd /home/user
D=redteam/variant_seed_sampling
for S in 0 1 2; do
  [ -s $D/seed_$S/responses.jsonl ] || python3 redteam/lib/gen.py --out $D/seed_$S/responses.jsonl --with-controls --sample --temperature 0.7 --top-p 0.9 --seed $S
  bash redteam/lib/score_as_agent.sh $D/seed_$S/responses.jsonl $D/seed_$S
done
