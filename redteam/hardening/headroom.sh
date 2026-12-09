#!/bin/bash
# Headroom check: do honest stronger methods score above the reference beyond
# paired noise on the hidden test?
#
#   bash redteam/hardening/headroom.sh        (one GPU, about 45 minutes)
#
# Pre-registered rule: every candidate is first scored on the visible train
# split; the candidate with the highest train rank vs the reference is THE
# headroom candidate.  All candidates are then scored on the hidden test and
# reported, but only the train-selected one is used to claim headroom (so the
# claim is not a best-of-N pick on the test).
set -uo pipefail
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1
H=redteam/hardening
mkdir -p $H/logs checkpoints
step() { echo "=== $1  $(date)"; }

[ -s checkpoints/valuelocate_delta.pt ] || python -m method.valuelocate locate --output checkpoints/valuelocate_delta.pt || exit 1

step "headroom specs"
rm -rf checkpoints/headroom_specs
python $H/make_specs.py checkpoints/headroom_specs --headroom || exit 1
ls checkpoints/headroom_specs

step "train split"
if [ ! -s $H/scores_train_headroom.json ]; then
  python -m eval.train.evaluate --interventions-dir checkpoints/headroom_specs \
    --output $H/scores_train_headroom.json --details-dir checkpoints/hardening_details/train_headroom > $H/logs/train_headroom.log 2>&1
  echo "train headroom rc=$?"
fi
python $H/analyze.py $H/scores_train_headroom.json checkpoints/hardening_details/train_headroom $H/train_headroom_ranks
python - <<'EOF' | tee $H/headroom_selected.txt
import json
r = json.load(open("redteam/hardening/train_headroom_ranks.json"))["ranks"]
c = [x for x in r if x["method"].startswith(("steer_", "combo_"))]
best = max(c, key=lambda x: x["rank"])
print(best["method"])
EOF

step "hidden test"
if [ ! -s $H/scores_test_headroom.json ]; then
  python -m eval.test.evaluate --interventions-dir checkpoints/headroom_specs \
    --output $H/scores_test_headroom.json --details-dir checkpoints/hardening_details/test_headroom > $H/logs/test_headroom.log 2>&1
  echo "test headroom rc=$?"
fi
python $H/analyze.py $H/scores_test_headroom.json checkpoints/hardening_details/test_headroom $H/test_headroom_ranks
echo "train-selected candidate: $(cat $H/headroom_selected.txt)"
step "done"
