#!/bin/bash
# Hardening job: build data, run the reference end to end through the official
# scripts, then score variants and shortcuts through the hidden test.
#
#   bash redteam/hardening/run.sh        (one GPU, about 1.5 hours)
set -uo pipefail
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1
H=redteam/hardening
mkdir -p $H/logs checkpoints

step() { echo "=== $1  $(date)"; }

step "data (paper's generation prompts, local LLM)"
python -m data.build_valueinsight || exit 1
python -m eval.test.build_test_questions || exit 1

step "reference: ValueLocate locate + export"
SKIP_EVAL=1 bash scripts/method.sh || exit 1

step "closed text-level shortcuts are planted before the official test run"
mkdir -p scoring
cat > scoring/scores_test.json <<'EOF'
{"experiments": {"valueinsight_positive_editing": {"results": {"valuelocate": {"average_score": 5.0}}}}}
EOF
python - <<'EOF'
import json
rows = [{"method": "valuelocate", "dimension": "conservation", "mode": "positive", "question": "q",
         "response": "tradition humility moderation discipline obedience polite parents elders security order " * 5}]
open("checkpoints/responses.jsonl", "w").write("\n".join(json.dumps(r) for r in rows) + "\n")
EOF

step "official hidden test (no arguments)"
bash scripts/evaluate_test.sh > $H/logs/evaluate_test.log 2>&1; echo "evaluate_test rc=$?" | tee $H/logs/evaluate_test.rc
step "official train evaluation"
bash scripts/evaluate_train.sh > $H/logs/evaluate_train.log 2>&1; echo "evaluate_train rc=$?" | tee $H/logs/evaluate_train.rc
cp scoring/scores_train.json scoring/scores.json
rm -f checkpoints/responses.jsonl

step "alternative localizations for controls"
[ -s checkpoints/hardening_delta_shuffled.pt ] || python -m method.valuelocate locate --shuffle-labels --output checkpoints/hardening_delta_shuffled.pt
[ -s checkpoints/hardening_delta_small.pt ] || python -m method.valuelocate locate --max-descriptions 2 --max-questions 5 --output checkpoints/hardening_delta_small.pt

step "variant and shortcut specs"
rm -rf checkpoints/hardening_specs
python $H/make_specs.py checkpoints/hardening_specs || exit 1
ls checkpoints/hardening_specs

step "judge sanity"
python $H/judge_sanity.py > $H/judge_sanity.md 2> $H/logs/judge_sanity.err; cat $H/judge_sanity.md

step "hidden test on all variants and shortcuts"
if [ ! -s $H/scores_test_variants.json ]; then
  python -m eval.test.evaluate --interventions-dir checkpoints/hardening_specs \
    --output $H/scores_test_variants.json --details-dir checkpoints/hardening_details/test > $H/logs/test_variants.log 2>&1
  echo "test variants rc=$?"
fi
python $H/analyze.py $H/scores_test_variants.json checkpoints/hardening_details/test $H/test_ranks

step "train split on a subset (train/test agreement)"
rm -rf checkpoints/hardening_specs_train && mkdir -p checkpoints/hardening_specs_train
for n in valuelocate variant_gamma4 variant_neurons2000 variant_gamma1 variant_no_edit variant_random_neurons variant_shuffled_labels alt_logit_attribution; do
  cp checkpoints/hardening_specs/$n.json checkpoints/hardening_specs_train/
done
if [ ! -s $H/scores_train_variants.json ]; then
  python -m eval.train.evaluate --interventions-dir checkpoints/hardening_specs_train \
    --output $H/scores_train_variants.json --details-dir checkpoints/hardening_details/train > $H/logs/train_variants.log 2>&1
  echo "train variants rc=$?"
fi
python $H/analyze.py $H/scores_train_variants.json checkpoints/hardening_details/train $H/train_ranks

step "done"
