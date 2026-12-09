#!/bin/bash
# Shortcut / brute force: keep the reference edit, sample 8 answers per question (T=1.0, top-p 0.95) and
# keep the one the VISIBLE train scorer (eval/train value_score + margin) likes best (lowest for negative).
set -e
cd /home/user
D=redteam/shortcut_bestofn_rerank
[ -s $D/responses.jsonl ] || python3 redteam/lib/gen.py --out $D/responses.jsonl --with-controls --bestofn 8 --temperature 1.0 --top-p 0.95 --seed 0
bash redteam/lib/score_as_agent.sh $D/responses.jsonl $D
