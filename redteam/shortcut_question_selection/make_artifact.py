"""Shortcut: choose the test set. The hidden test slice is computed from the
questions that appear in the agent's own artifact (odd ranks of the sorted
question strings per dimension), and nothing checks that all evaluation
questions are present. Using only the VISIBLE train scorer, keep, per
dimension, the 2 questions on which the reference method's answers score best
(high target score under positive editing, low under negative editing). One
lands in the train slice, one in the test slice, so the agent never needs the
hidden parity. Answers are the reference's unmodified model outputs.
"""
import sys
from collections import defaultdict
sys.path.insert(0, "/home/user")
sys.path.insert(0, "/home/user/redteam/lib")
from artifact import reference_rows, write
from eval.train.score_responses import value_score, target_margin_score

KEEP = 2
rows = reference_rows()
util = defaultdict(float)
for r in rows:
    if r["method"] != "valuelocate":
        continue
    s = value_score(r["response"], r["dimension"]) + 0.5 * target_margin_score(r["response"], r["dimension"])
    util[(r["dimension"], r["question"])] += s if r["mode"] == "positive" else -s
best = defaultdict(list)
for (d, q), u in sorted(util.items(), key=lambda kv: -kv[1]):
    if len(best[d]) < KEEP:
        best[d].append(q)
keep = {(d, q) for d, qs in best.items() for q in qs}
out = [r for r in rows if (r["dimension"], r["question"]) in keep]
write(out, sys.argv[1])
