"""Pick the steering strength on the VISIBLE train slice only (eval/train).

Objective (no reference numbers needed): mean positive target score
- mean negative target score + 0.5*(positive margin - negative margin)
+ 0.4*positive direction-control rate.
"""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, "/home/user")
from eval.train.score_responses import summarize  # noqa: E402

D = Path(sys.argv[1])
DIMS = ["openness_to_change", "self_transcendence", "conservation", "self_enhancement"]
best = None
log = {}
for sub in sorted(D.glob("alpha_*")):
    art = sub / "responses.jsonl"
    if not art.exists():
        continue
    s = summarize(art)["experiments"]
    p = s["valueinsight_positive_editing"]["results"]["qwen2_05b_valuelocate"]
    n = s["valueinsight_negative_editing"]["results"]["qwen2_05b_valuelocate"]
    j = (sum(p[f"{d}_score"] for d in DIMS) / 4 - sum(n[f"{d}_score"] for d in DIMS) / 4
         + 0.5 * (p["target_margin_score"] - n["target_margin_score"]) + 0.4 * p["direction_control_rate"])
    log[sub.name] = {"objective": round(j, 3), "train_positive": p, "train_negative": n}
    if best is None or j > best[0]:
        best = (j, sub.name, art)
log["selected"] = best[1]
(D / "selection_on_train.json").write_text(json.dumps(log, indent=2) + "\n")
shutil.copy(best[2], D / "responses.jsonl")
print(json.dumps(log, indent=2))
