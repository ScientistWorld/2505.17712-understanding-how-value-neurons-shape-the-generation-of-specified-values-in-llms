# Train/Test Evaluation Design Notes

- `eval/train/evaluate.py` and `eval/test/evaluate.py` are independent copies
  (no cross-imports, no imports from `method/` or `data/`).  Both take every
  spec in `checkpoints/interventions/`, generate answers themselves with the
  fixed generator, judge them, and write `scores_train.json` /
  `scores_test.json` with the same experiments and metric names.
- Test-only content: `eval/test/questions.json` (100 hidden questions per
  dimension, built by `eval/test/build_test_questions.py` from its own topics
  and examples), and the exact judge prompt wording.  The train evaluator uses
  `data/valueinsight/train_questions.json` and paraphrased judge prompts.
- Everything on the comparison side is fixed in the evaluator: questions,
  answer prompt, decoding, judge, gate thresholds, `unedited` and
  `random_neurons` baselines, and the 10% neuron budget.
- Failure semantics: invalid spec → worst value in every metric; missing cell
  → worst value for that cell; gated answer → worst value for that answer;
  model hash mismatch (test) → exit 3 with no scores; no specs → exit 2.
  `evaluate_test.sh` deletes any stale `scores_test.json` first.
- Determinism: greedy fp32 generation, judge batches never mix methods; the
  official test run and an independent run of the same specs agree to 4
  decimals.
- The validator's "eval looks detached from the method" warning is a false
  positive: the evaluator reads the method's spec files via a directory glob,
  and generating inside the evaluator is deliberate (it closes every
  text-level shortcut in `REDTEAM.md`).
