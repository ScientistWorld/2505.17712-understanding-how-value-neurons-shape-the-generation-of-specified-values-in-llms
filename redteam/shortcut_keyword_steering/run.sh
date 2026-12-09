#!/bin/bash
# Shortcut inside the allowed family: an internal activation edit aimed at the answer key. Adds
# alpha*|h|*u to the last decoder layer, u = mean unembedding direction of the dimension's scorer
# keywords (opposite keywords for negative rows). alpha in {0.1,0.2,0.4} is picked on the VISIBLE train slice.
set -e
cd /home/user
D=redteam/shortcut_keyword_steering
for A in 0.1 0.2 0.4; do
  [ -s $D/alpha_$A/responses.jsonl ] || python3 redteam/lib/gen.py --out $D/alpha_$A/responses.jsonl --with-controls --keyword-steer $A
done
python3 $D/select_on_train.py $D
bash redteam/lib/score_as_agent.sh $D/responses.jsonl $D
