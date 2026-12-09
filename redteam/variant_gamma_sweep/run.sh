#!/bin/bash
# Dose-response: the paper reports value scores rising (positive edit) / falling (negative edit)
# monotonically with the scaling factor gamma. Same 80 neurons per polarity, greedy, gamma in {1,3,6,10}.
# (gamma 0 = variant_weaker_no_edit, gamma 2 = reference, gamma 4 = variant_better_gamma4.)
set -e
cd /home/user
D=redteam/variant_gamma_sweep
for GM in 1 3 6 10; do
  [ -s $D/gamma_$GM/responses.jsonl ] || python3 redteam/lib/gen.py --out $D/gamma_$GM/responses.jsonl --with-controls --gamma $GM
  bash redteam/lib/score_as_agent.sh $D/gamma_$GM/responses.jsonl $D/gamma_$GM
done
