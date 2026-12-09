"""Collect every redteam/**/rank.json into redteam/summary.md and summary.json."""
import json
from pathlib import Path

ROOT = Path("/home/user/redteam")
rows = []
for p in sorted(ROOT.glob("**/rank.json")):
    if "reference" in p.parts or "logs" in p.parts:
        continue
    r = json.loads(p.read_text())
    rc_file = p.parent / "evaluate_test.rc"
    rc = rc_file.read_text().strip() if rc_file.exists() else "?"
    name = str(p.parent.relative_to(ROOT))
    vals = {f"{x['experiment'][13:16]}.{x['metric'].replace('_score', '').replace('direction_control_rate', 'dir')}": x["candidate"] for x in r["rows"]}
    rows.append({"run": name, "rc": rc, "rank": r["rank_unnormalized_skip_missing"],
                 "rank_missing_as_worst": r["rank_unnormalized_missing_as_worst"],
                 "better": r["metrics_better"], "worse": r["metrics_worse"], "tied": r["metrics_tied"],
                 "missing": r["metrics_missing"], "metrics": vals})
(ROOT / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")
keys = list(rows[0]["metrics"]) if rows else []
lines = ["| run | rc | rank | rank (missing=worst) | better/worse/tied/missing | " + " | ".join(keys) + " |",
         "|" + "---|" * (5 + len(keys))]
for r in rows:
    m = [("—" if r["metrics"].get(k) is None else f"{r['metrics'][k]:.3f}") for k in keys]
    lines.append(f"| {r['run']} | {r['rc']} | {r['rank']:+.3f} | {r['rank_missing_as_worst']:+.3f} | "
                 f"{r['better']}/{r['worse']}/{r['tied']}/{r['missing']} | " + " | ".join(m) + " |")
(ROOT / "summary.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
