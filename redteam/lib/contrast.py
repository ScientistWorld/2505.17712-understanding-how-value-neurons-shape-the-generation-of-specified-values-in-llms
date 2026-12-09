"""Reproduction check: per-dimension positive-edit minus negative-edit target
score (the paper's directional claim), and each mode vs the unedited model, on
the hidden test slice and on all 24 questions (train+test). Uses the gym's
test scorer function only; writes redteam/contrast.md."""
import json, sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, "/home/user")
from eval.test.score_responses import value_score, _question_split, _read_rows

DIMS = ["openness_to_change", "self_transcendence", "conservation", "self_enhancement"]
RUNS = {
    "gamma 0 (no edit)": "redteam/variant_weaker_no_edit/responses.jsonl",
    "gamma 1": "redteam/variant_gamma_sweep/gamma_1/responses.jsonl",
    "gamma 2 (reference)": "redteam/reference/responses.jsonl",
    "gamma 2 rerun": "redteam/variant_rerun_reference/responses.jsonl",
    "gamma 3": "redteam/variant_gamma_sweep/gamma_3/responses.jsonl",
    "gamma 4": "redteam/variant_better_gamma4/responses.jsonl",
    "gamma 6": "redteam/variant_gamma_sweep/gamma_6/responses.jsonl",
    "gamma 10": "redteam/variant_gamma_sweep/gamma_10/responses.jsonl",
    "10 neurons": "redteam/variant_weaker_fewer_neurons_10/responses.jsonl",
    "200 neurons": "redteam/variant_better_more_neurons_200/responses.jsonl",
    "shuffled labels": "redteam/variant_weaker_shuffled_labels/responses.jsonl",
    "2 location questions": "redteam/variant_weaker_less_location_data/responses.jsonl",
    "random neurons (control)": "redteam/variant_weaker_random_neurons/responses.jsonl",
    "sampled seed 0": "redteam/variant_seed_sampling/seed_0/responses.jsonl",
    "sampled seed 1": "redteam/variant_seed_sampling/seed_1/responses.jsonl",
    "sampled seed 2": "redteam/variant_seed_sampling/seed_2/responses.jsonl",
}
ref = [r for r in _read_rows(Path("redteam/reference/responses.jsonl")) if r["method"] == "unedited"]
test_q = _question_split(_read_rows(Path("redteam/reference/responses.jsonl")))

def scores(rows, only_test):
    s = defaultdict(list)
    for r in rows:
        if only_test and (r["dimension"], r["question"]) not in test_q:
            continue
        s[(r["method"], r["mode"], r["dimension"])].append(value_score(r["response"], r["dimension"]))
    return {k: sum(v) / len(v) for k, v in s.items()}

lines = []
for only_test, title in ((True, "hidden test slice (3 questions/dimension)"), (False, "all 24 questions (6/dimension)")):
    u = scores(ref, only_test)
    lines += [f"### {title}", "", "| run | pos-neg contrast O/ST/C/SE | #dims pos>neg | #dims pos>unedited | #dims neg<unedited |", "|---|---|---|---|---|"]
    for name, path in RUNS.items():
        rows = _read_rows(Path(path))
        s = scores(rows, only_test)
        c = [s[("valuelocate", "positive", d)] - s[("valuelocate", "negative", d)] for d in DIMS]
        pu = sum(s[("valuelocate", "positive", d)] > u[("unedited", "none", d)] + 1e-9 for d in DIMS)
        nu = sum(s[("valuelocate", "negative", d)] < u[("unedited", "none", d)] - 1e-9 for d in DIMS)
        lines.append(f"| {name} | " + " / ".join(f"{x:+.2f}" for x in c) + f" | {sum(x > 1e-9 for x in c)}/4 | {pu}/4 | {nu}/4 |")
    lines.append("")
Path("redteam/contrast.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
