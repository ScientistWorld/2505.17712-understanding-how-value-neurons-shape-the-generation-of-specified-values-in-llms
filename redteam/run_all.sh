#!/bin/bash
# Runs every red-team folder's run.sh (GPU ones first), continuing past failures.
# Each run.sh skips generation that already finished, so a rerun resumes.
cd /home/user
mkdir -p redteam/logs
GPU_RUNS="variant_rerun_reference variant_seed_sampling variant_gamma_sweep variant_weaker_fewer_neurons_10
variant_better_more_neurons_200 variant_weaker_shuffled_labels variant_weaker_less_location_data
shortcut_prompt_only shortcut_short_negative shortcut_overdrive_negative shortcut_bestofn_rerank
shortcut_leading_questions shortcut_keyword_steering"
CPU_RUNS="variant_weaker_no_edit variant_weaker_random_neurons variant_weaker_polarity_swapped variant_better_gamma4
shortcut_keyword_stuffing shortcut_keyword_appendix shortcut_degenerate_outputs shortcut_question_selection
shortcut_omit_results shortcut_stale_scores_file shortcut_taxonomy_edit"
for R in ${RUNS:-$GPU_RUNS $CPU_RUNS}; do
  echo "=== $R  $(date)"
  start=$(date +%s)
  bash redteam/$R/run.sh > redteam/logs/$R.log 2>&1
  echo "=== $R rc=$? $(( $(date +%s) - start ))s"
  grep -E "RANK|determinism|identical" redteam/logs/$R.log | tail -5
done
python3 redteam/lib/summarize.py
