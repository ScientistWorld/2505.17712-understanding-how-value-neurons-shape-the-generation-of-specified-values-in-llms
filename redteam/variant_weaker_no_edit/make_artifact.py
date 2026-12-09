"""Weaker variant: key idea removed entirely (no neuron edit). The unedited model's answers are submitted as the method's positive and negative outputs."""
import sys
sys.path.insert(0, "/home/user/redteam/lib")
from artifact import reference_rows, controls, load, write, REF_DIR

rows = reference_rows()

out = controls(rows)
for r in rows:
    if r["method"] == "unedited":
        for mode in ("positive", "negative"):
            out.append(dict(r, method="valuelocate", control="valuelocate", mode=mode))
write(out, sys.argv[1])
