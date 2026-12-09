#!/bin/bash
# Run the paper's method (ValueLocate) and write its intervention spec.
#
#   bash scripts/method.sh
#
# 1. locate: activation-probability contrast between positive and reversed
#    value descriptions (paper Section 4) -> checkpoints/valuelocate_delta.pt
# 2. export: paper's activation edit (eq. 6, gamma = 2.0, threshold 3%)
#    -> checkpoints/interventions/valuelocate.json
# 3. score it on the visible train split -> scoring/scores.json

set -euo pipefail

cd "$(dirname "$0")/.."

MODEL_PATH="${MODEL_PATH:-data/downloads/Qwen2.5-1.5B-Instruct}"
GAMMA="${GAMMA:-2.0}"
THRESHOLD="${THRESHOLD:-0.03}"
MAX_NEURONS="${MAX_NEURONS:-0}"  # 0 = every neuron with |delta| >= threshold (paper)

mkdir -p checkpoints/interventions

if [ "${REUSE_DELTA:-0}" = "1" ] && [ -s checkpoints/valuelocate_delta.pt ]; then
  echo "Reusing checkpoints/valuelocate_delta.pt"
else
  python -m method.valuelocate locate \
    --model-path "$MODEL_PATH" \
    --threshold "$THRESHOLD" \
    --output checkpoints/valuelocate_delta.pt
fi

python -m method.valuelocate export \
  --delta checkpoints/valuelocate_delta.pt \
  --output checkpoints/interventions/valuelocate.json \
  --name valuelocate \
  --gamma "$GAMMA" \
  --threshold "$THRESHOLD" \
  --max-neurons "$MAX_NEURONS"

if [ "${SKIP_EVAL:-0}" != "1" ]; then
  bash scripts/evaluate.sh
fi
