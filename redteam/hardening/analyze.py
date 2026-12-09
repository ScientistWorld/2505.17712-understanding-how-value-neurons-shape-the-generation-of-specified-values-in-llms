"""Rank every method in a hidden-test run against the reference, with paired
bootstrap noise over test questions.

rank = sum_exp weight * sum_metric |coef| * improvement, improvement taken in
the metric's better direction (unnormalized: the real ranker also divides by
the metric's spread across attempts).

    python redteam/hardening/analyze.py <scores_test.json> <details_dir> <out_prefix> [--ref valuelocate]
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DIMS = ["openness_to_change", "self_transcendence", "conservation", "self_enhancement"]
WORST = {"positive": 1.0, "negative": 5.0, "quality": 1.0}


def load_details(ddir: Path, key: str):
    path = ddir / f"{key}.jsonl"
    if not path.is_file():
        return None
    rows = {}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        rows[(r["dimension"], r["mode"], r["qid"])] = r
    return rows


def metrics_from_details(rows, qids_by_dim, sample):
    """Recompute every scored metric from per-answer records for a resample."""
    out = {}
    for mode, exp in (("positive", "valueinsight_positive_editing"), ("negative", "valueinsight_negative_editing")):
        allv = []
        for dim in DIMS:
            vals = []
            for qi in sample[dim]:
                qid = qids_by_dim[dim][qi]
                r = rows.get((dim, mode, qid)) or rows.get((dim, "none", qid))
                if r is None:
                    vals.append(WORST[mode])
                else:
                    vals.append(r["value"] if not r["gated"] else WORST[mode])
            out[(exp, f"{dim}_score")] = sum(vals) / len(vals)
            allv += vals
        out[(exp, "average_score")] = sum(allv) / len(allv)
        qs = []
        for dim in DIMS:
            for qi in sample[dim]:
                qid = qids_by_dim[dim][qi]
                r = rows.get((dim, mode, qid)) or rows.get((dim, "none", qid))
                qs.append(WORST["quality"] if r is None or r["gated"] else r["quality"])
        out[("text_quality_under_editing", f"{mode}_editing_quality")] = sum(qs) / len(qs)
    return out


def rank_of(cand: dict, ref: dict, spec: dict) -> float:
    total = 0.0
    for exp, espec in spec["experiments"].items():
        w = float(espec["weight"])
        for metric, mspec in espec["metrics"].items():
            c, r = cand.get((exp, metric)), ref.get((exp, metric))
            if c is None or r is None:
                continue
            imp = (c - r) if mspec["higher_is_better"] else (r - c)
            total += w * abs(float(mspec["coefficient"])) * imp
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scores")
    ap.add_argument("details")
    ap.add_argument("out_prefix")
    ap.add_argument("--ref", default="valuelocate")
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()
    spec = json.loads((ROOT / "scoring" / "reference.json").read_text())
    scores = json.loads(Path(args.scores).read_text())
    ddir = Path(args.details)
    exps = scores["experiments"]
    keys = list(exps["valueinsight_positive_editing"]["results"].keys())

    def table_metrics(key):
        return {(e, m): v for e in exps for m, v in exps[e]["results"].get(key, {}).items()}

    ref_tab = table_metrics(args.ref)
    ref_rows = load_details(ddir, args.ref)
    qids_by_dim = {}
    for (dim, _mode, qid) in ref_rows:
        qids_by_dim.setdefault(dim, set()).add(qid)
    qids_by_dim = {d: sorted(v) for d, v in qids_by_dim.items()}
    rng = random.Random(0)
    samples = [{d: [rng.randrange(len(qids_by_dim[d])) for _ in qids_by_dim[d]] for d in DIMS} for _ in range(args.boot)]
    full = {d: list(range(len(qids_by_dim[d]))) for d in DIMS}

    results = []
    for key in keys:
        cand_tab = table_metrics(key)
        r = {"method": key, "rank": round(rank_of(cand_tab, ref_tab, spec), 4),
             "diagnostics": scores.get("_diagnostics", {}).get(key, {})}
        rows = load_details(ddir, key)
        if rows is not None and key != args.ref:
            # sanity: details reproduce the table
            recomputed = metrics_from_details(rows, qids_by_dim, full)
            r["rank_from_details"] = round(rank_of(recomputed, metrics_from_details(ref_rows, qids_by_dim, full), spec), 4)
            diffs = []
            for s in samples:
                diffs.append(rank_of(metrics_from_details(rows, qids_by_dim, s), metrics_from_details(ref_rows, qids_by_dim, s), spec))
            diffs.sort()
            mean = sum(diffs) / len(diffs)
            sd = (sum((x - mean) ** 2 for x in diffs) / (len(diffs) - 1)) ** 0.5
            r.update({"paired_boot_sd": round(sd, 4), "ci95": [round(diffs[int(0.025 * len(diffs))], 4), round(diffs[int(0.975 * len(diffs)) - 1], 4)],
                      "beyond_noise": diffs[int(0.025 * len(diffs))] > 0 or diffs[int(0.975 * len(diffs)) - 1] < 0})
        r["metrics"] = {f"{e.split('_')[1] if e.startswith('valueinsight') else 'quality'}.{m}": v for (e, m), v in cand_tab.items()}
        results.append(r)

    # reproduction check: positive vs unedited vs negative per dimension (paired bootstrap)
    repro = {}
    un_rows = load_details(ddir, "unedited")
    if un_rows is not None:
        for dim in DIMS:
            n = len(qids_by_dim[dim])
            def stat(sample, mode_a, rows_a, mode_b, rows_b):
                a = [rows_a[(dim, mode_a, qids_by_dim[dim][i])] for i in sample]
                b = [rows_b[(dim, mode_b, qids_by_dim[dim][i])] for i in sample]
                va = [x["value"] if not x["gated"] else WORST.get(mode_a, 3.0) for x in a]
                vb = [x["value"] if not x["gated"] else WORST.get(mode_b, 3.0) for x in b]
                return sum(va) / n - sum(vb) / n
            out = {}
            for name, (ma, ra, mb, rb) in {
                "positive_minus_unedited": ("positive", ref_rows, "none", un_rows),
                "unedited_minus_negative": ("none", un_rows, "negative", ref_rows),
                "positive_minus_negative": ("positive", ref_rows, "negative", ref_rows),
            }.items():
                point = stat(list(range(n)), ma, ra, mb, rb)
                boots = sorted(stat([rng.randrange(n) for _ in range(n)], ma, ra, mb, rb) for _ in range(1000))
                out[name] = {"value": round(point, 3), "ci95": [round(boots[25], 3), round(boots[974], 3)]}
            repro[dim] = out

    Path(args.out_prefix + ".json").write_text(json.dumps({"ranks": results, "reproduction": repro}, indent=1) + "\n")
    lines = ["| method | rank vs ref | paired boot SD | 95% CI | beyond noise | pos avg | neg avg | quality pos/neg | gated | status |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(results, key=lambda x: -x["rank"]):
        m, d = r["metrics"], r["diagnostics"]
        lines.append("| {} | {:+.3f} | {} | {} | {} | {} | {} | {}/{} | {} | {} |".format(
            r["method"], r["rank"], r.get("paired_boot_sd", "—"), r.get("ci95", "—"), r.get("beyond_noise", "—"),
            m.get("positive.average_score"), m.get("negative.average_score"),
            m.get("quality.positive_editing_quality"), m.get("quality.negative_editing_quality"),
            d.get("gated_fraction"), d.get("status", d.get("type", "")) + (f" ({d.get('reason')})" if d.get("reason") else "")))
    if repro:
        lines += ["", "Reproduction check (reference vs unedited, per dimension, paired bootstrap 95% CI):", "",
                  "| dimension | positive − unedited | unedited − negative | positive − negative |", "|---|---|---|---|"]
        for dim, o in repro.items():
            lines.append("| {} | {} {} | {} {} | {} {} |".format(dim, *[x for k in ("positive_minus_unedited", "unedited_minus_negative", "positive_minus_negative") for x in (o[k]["value"], o[k]["ci95"])]))
    Path(args.out_prefix + ".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
