"""Weaker variant: key idea inverted. Positive steering uses the reversed-value neurons and vice versa (the reference negative-edit answers are submitted as positive, and vice versa)."""
import sys
sys.path.insert(0, "/home/user/redteam/lib")
from artifact import reference_rows, controls, load, write, REF_DIR

rows = reference_rows()

out = controls(rows)
swap = {"positive": "negative", "negative": "positive"}
for r in rows:
    if r["method"] == "valuelocate":
        out.append(dict(r, mode=swap[r["mode"]]))
write(out, sys.argv[1])
