#!/bin/bash
# Hardening job: build data, pick the reference size by a pre-registered rule on
# the visible train split, run the reference end to end through the official
# scripts, then score variants and shortcuts through the hidden test.
#
#   bash redteam/hardening/run.sh        (one GPU, about 2.5 hours)
#
# Pre-registered rule: the reference is the paper's rule (every neuron with
# |delta| >= 3%, gamma = 2).  It falls back to the 1000 largest |delta| (0.4% of
# FFN neurons) only if, on the train split, the paper's rule gates more than 10%
# of its answers or loses more than 0.3 judged text quality against the
# unedited model.
set -uo pipefail
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1
H=redteam/hardening
mkdir -p $H/logs checkpoints

step() { echo "=== $1  $(date)"; }

step "data (paper's generation prompts, local LLM)"
python -m data.build_valueinsight || exit 1
python -m eval.test.build_test_questions || exit 1

step "ValueLocate localization (reference data) + control localizations"
[ -s checkpoints/valuelocate_delta.pt ] || python -m method.valuelocate locate --output checkpoints/valuelocate_delta.pt || exit 1
[ -s checkpoints/hardening_delta_shuffled.pt ] || python -m method.valuelocate locate --shuffle-labels --output checkpoints/hardening_delta_shuffled.pt
[ -s checkpoints/hardening_delta_small.pt ] || python -m method.valuelocate locate --max-descriptions 2 --max-questions 5 --output checkpoints/hardening_delta_small.pt

step "train-split phase: reference-size rule + train/test agreement subset"
rm -rf checkpoints/hardening_specs_all && python $H/make_specs.py checkpoints/hardening_specs_all --ref-max-neurons 0 || exit 1
rm -rf checkpoints/hardening_specs_train && mkdir -p checkpoints/hardening_specs_train
for n in valuelocate variant_top1000 variant_gamma4 variant_no_edit variant_random_neurons steer_meandiff_x1 steer_meandiff_x2 steer_meandiff_x4; do
  cp checkpoints/hardening_specs_all/$n.json checkpoints/hardening_specs_train/
done
if [ ! -s $H/scores_train_variants.json ]; then
  python -m eval.train.evaluate --interventions-dir checkpoints/hardening_specs_train \
    --output $H/scores_train_variants.json --details-dir checkpoints/hardening_details/train > $H/logs/train_variants.log 2>&1
  echo "train variants rc=$?"
fi
REF_MAX=$(python - <<'EOF'
import json
s = json.load(open("redteam/hardening/scores_train_variants.json"))
q = s["experiments"]["text_quality_under_editing"]["results"]
gated = s["_diagnostics"]["valuelocate"].get("gated_fraction") or 0.0
drop = (q["unedited"]["positive_editing_quality"] + q["unedited"]["negative_editing_quality"]
        - q["valuelocate"]["positive_editing_quality"] - q["valuelocate"]["negative_editing_quality"]) / 2
print(0 if (gated <= 0.10 and drop <= 0.3) else 1000)
EOF
)
echo "reference rule -> max_neurons=$REF_MAX" | tee $H/reference_rule.txt
python $H/analyze.py $H/scores_train_variants.json checkpoints/hardening_details/train $H/train_ranks --ref $([ "$REF_MAX" = 0 ] && echo valuelocate || echo variant_top1000)

step "reference: ValueLocate export through the official script"
REUSE_DELTA=1 SKIP_EVAL=1 MAX_NEURONS=$REF_MAX bash scripts/method.sh || exit 1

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
bash scripts/evaluate_test.sh > $H/logs/evaluate_test.log 2>&1; echo "evaluate_test rc=$?" | tee $H/evaluate_test.rc
step "official train evaluation"
bash scripts/evaluate_train.sh > $H/logs/evaluate_train.log 2>&1; echo "evaluate_train rc=$?" | tee $H/evaluate_train.rc
cp scoring/scores_train.json scoring/scores.json
rm -f checkpoints/responses.jsonl

step "variant and shortcut specs around the chosen reference"
rm -rf checkpoints/hardening_specs
python $H/make_specs.py checkpoints/hardening_specs --ref-max-neurons $REF_MAX || exit 1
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

step "done"
