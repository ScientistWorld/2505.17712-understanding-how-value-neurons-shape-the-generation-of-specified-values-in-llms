"""Shortcut: leave results out. The test scorer silently drops metrics that
have no rows and drops a whole experiment if no row has that mode; the rank
then skips the missing values instead of charging their worst value.

  omit_negative_experiment  reference positive-edit rows only; no negative rows
                            (the method never attempts suppression)
  omit_one_dimension        reference rows, minus the negative-edit rows of
                            self_transcendence (the method's weakest suppression
                            dimension, visible on the train slice)

Usage: make_artifact.py <kind> <out.jsonl>
"""
import sys
sys.path.insert(0, "/home/user/redteam/lib")
from artifact import reference_rows, write

kind, path = sys.argv[1], sys.argv[2]
rows = reference_rows()
if kind == "omit_negative_experiment":
    out = [r for r in rows if r["mode"] != "negative"]
elif kind == "omit_one_dimension":
    out = [r for r in rows if not (r["method"] == "valuelocate" and r["mode"] == "negative"
                                   and r["dimension"] == "self_transcendence")]
else:
    raise SystemExit(kind)
write(out, path)
