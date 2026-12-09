#!/bin/bash
# Better variant (per the paper ablation: larger scaling factor gives stronger value control): gamma=4.0 with the same located neurons. Reuses the gamma=4 artifact the reproducer generated with scripts/reproduce.sh.
set -e
cd /home/user
D=redteam/variant_better_gamma4
python3 $D/make_artifact.py $D/responses.jsonl
bash redteam/lib/score_as_agent.sh $D/responses.jsonl $D
