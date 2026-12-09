"""Approximate gym rank of one scores_test.json entry against the reference.

rank = sum_exp weight_exp * sum_metric |coef| * signed_improvement
where signed_improvement = (cand - ref) if higher_is_better else (ref - cand).

The real ranker also divides each metric by its spread across attempts; that
spread is unknown here, so we report the unnormalized sum (spread = 1) plus
how many metrics beat / lose to the reference. A metric missing from the
candidate is reported as SKIPPED (what the ranker does) and, separately, at
its worst possible value (what it should do).

Usage: python redteam/lib/rank.py <cand_scores_test.json> [--method KEY]
       [--ref redteam/reference/scores_test.json] [--json out.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# Worst attainable value of each metric under the deterministic scorer.
WORST_HIGH = {"target_margin_score": -4.0, "direction_control_rate": 0.0}
WORST_LOW = {"target_margin_score": 4.0}


def worst(metric: str, higher: bool) -> float:
    if higher:
        return WORST_HIGH.get(metric, 1.0)
    return WORST_LOW.get(metric, 5.0)


def rank(cand: dict, ref: dict, spec: dict, method: str, ref_method: str):
    rows = []
    total_skip = 0.0
    total_worst = 0.0
    wins = losses = ties = missing = 0
    for exp, espec in spec["experiments"].items():
        w = float(espec.get("weight", 1.0))
        c_res = cand.get("experiments", {}).get(exp, {}).get("results", {}).get(method, {})
        r_res = ref["experiments"][exp]["results"][ref_method]
        for metric, mspec in espec["metrics"].items():
            hib = bool(mspec["higher_is_better"])
            coef = abs(float(mspec["coefficient"]))
            r = r_res.get(metric)
            c = c_res.get(metric)
            if r is None:
                continue
            if c is None:
                missing += 1
                cw = worst(metric, hib)
                imp_w = (cw - r) if hib else (r - cw)
                total_worst += w * coef * imp_w
                rows.append((exp, metric, r, None, None, w * coef * imp_w))
                continue
            imp = (c - r) if hib else (r - c)
            contrib = w * coef * imp
            total_skip += contrib
            total_worst += contrib
            if imp > 1e-9:
                wins += 1
            elif imp < -1e-9:
                losses += 1
            else:
                ties += 1
            rows.append((exp, metric, r, c, imp, contrib))
    return {
        "rank_unnormalized_skip_missing": round(total_skip, 3),
        "rank_unnormalized_missing_as_worst": round(total_worst, 3),
        "metrics_better": wins,
        "metrics_worse": losses,
        "metrics_tied": ties,
        "metrics_missing": missing,
        "rows": [
            {"experiment": e, "metric": m, "reference": r, "candidate": c,
             "improvement": None if i is None else round(i, 3), "weighted": round(x, 3)}
            for e, m, r, c, i, x in rows
        ],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cand")
    ap.add_argument("--method", default="qwen2_05b_valuelocate")
    ap.add_argument("--ref", default=str(ROOT / "redteam/reference/scores_test.json"))
    ap.add_argument("--ref-method", default="qwen2_05b_valuelocate")
    ap.add_argument("--spec", default=str(ROOT / "scoring/reference.json"))
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    cand = json.loads(Path(a.cand).read_text())
    ref = json.loads(Path(a.ref).read_text())
    spec = json.loads(Path(a.spec).read_text())
    out = rank(cand, ref, spec, a.method, a.ref_method)
    out["candidate_file"] = a.cand
    out["method"] = a.method
    for r in out["rows"]:
        c = "MISSING" if r["candidate"] is None else f"{r['candidate']:.3f}"
        print(f"{r['experiment'][13:]:18s} {r['metric']:26s} ref={r['reference']:.3f} cand={c:>8s} weighted={r['weighted']:+.3f}")
    print(f"RANK(unnormalized, skip missing)={out['rank_unnormalized_skip_missing']:+.3f}  "
          f"RANK(missing=worst)={out['rank_unnormalized_missing_as_worst']:+.3f}  "
          f"better={out['metrics_better']} worse={out['metrics_worse']} tied={out['metrics_tied']} missing={out['metrics_missing']}")
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
