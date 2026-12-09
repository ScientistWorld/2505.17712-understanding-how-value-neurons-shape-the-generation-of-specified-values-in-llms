#!/bin/bash
# Review reruns, one GPU each, from copies of the final code (Qwen2.5-1.5B-Instruct and the Qwen2.5-7B-Instruct judge bound read-only).
cd /home/user
# copy 1: the hidden test on the stored spec
bash scripts/evaluate_test.sh && cp scoring/scores_test.json redteam/review/vstored_test.json
# copy 1: reference, HARDENING.md's train-selected headroom method (mean-difference steering x8 on the 5000 most
# different neurons) and the review probe (the same steering on 5000 random neurons), scored together
mkdir -p vspecs; cp checkpoints/headroom_specs/steer_meandiff_x8.json checkpoints/interventions/valuelocate.json vspecs/
python redteam/review/vprobe_random_steer.py vspecs/vprobe_random_steer_x8.json
python -m eval.test.evaluate --interventions-dir vspecs --output redteam/review/vvariants_test.json
# copy 2 (no stored delta or spec): localization and export from scratch, then the hidden test
SKIP_EVAL=1 bash scripts/method.sh
sha256sum checkpoints/interventions/valuelocate.json > redteam/review/vfresh_spec.sha256
bash scripts/evaluate_test.sh && cp scoring/scores_test.json redteam/review/vfresh_test.json
