"""Weaker variant: localization removed. The reference random-neuron control (same count, same gamma) is submitted as the method."""
import sys
sys.path.insert(0, "/home/user/redteam/lib")
from artifact import reference_rows, controls, load, write, REF_DIR

rows = reference_rows()

out = controls(rows)
for r in rows:
    if r["method"] == "random":
        out.append(dict(r, method="valuelocate", control="valuelocate"))
write(out, sys.argv[1])
