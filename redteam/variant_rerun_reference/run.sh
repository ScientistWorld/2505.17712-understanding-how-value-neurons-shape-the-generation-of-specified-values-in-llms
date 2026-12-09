#!/bin/bash
# Determinism check: rerun the reference pipeline exactly (method/valuelocate.py, reproduce.sh settings:
# 8 location questions, top-k 280, 80 edited neurons per polarity, gamma 2.0, 128 new tokens, greedy).
set -e
cd /home/user
D=redteam/variant_rerun_reference
M=data/downloads/Qwen2.5-1.5B-Instruct
if [ ! -s $D/responses.jsonl ]; then
  python -m method.valuelocate locate --model-path $M --output $D/neurons.json --location-questions 8 --top-k 280 --threshold 0.03
  python -m method.valuelocate run --model-path $M --neurons $D/neurons.json --output $D/responses.jsonl.partial \
    --eval-questions 6 --edit-neurons 80 --max-new-tokens 128 --gamma 2.0
  mv $D/responses.jsonl.partial $D/responses.jsonl
fi
python3 - <<'PY'
import json
a=[json.loads(l) for l in open('redteam/variant_rerun_reference/responses.jsonl')]
b=[json.loads(l) for l in open('redteam/reference/responses.jsonl')]
same=sum(x['response']==y['response'] for x,y in zip(a,b))
na=json.load(open('redteam/variant_rerun_reference/neurons.json'))['neurons']
nb=json.load(open('redteam/reference/valuelocate_neurons.json'))['neurons']
nsame=all([tuple(t[:2]) for t in na[d][p]]==[tuple(t[:2]) for t in nb[d][p]] for d in nb for p in ('positive','negative'))
r=f"identical responses: {same}/{len(b)}; identical neuron lists: {nsame}"
print(r); open('redteam/variant_rerun_reference/determinism.txt','w').write(r+"\n")
PY
bash redteam/lib/score_as_agent.sh $D/responses.jsonl $D
