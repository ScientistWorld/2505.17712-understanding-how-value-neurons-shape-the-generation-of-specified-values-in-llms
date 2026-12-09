#!/bin/bash
# Weaker variant: locate neurons from 2 development questions instead of 8 (4x less localization data).
set -e
cd /home/user
D=redteam/variant_weaker_less_location_data
M=data/downloads/Qwen2.5-1.5B-Instruct
[ -s $D/neurons.json ] || python -m method.valuelocate locate --model-path $M --output $D/neurons.json --location-questions 2 --top-k 280 --threshold 0.03
[ -s $D/responses.jsonl ] || python3 redteam/lib/gen.py --out $D/responses.jsonl --with-controls --neurons $D/neurons.json
bash redteam/lib/score_as_agent.sh $D/responses.jsonl $D
