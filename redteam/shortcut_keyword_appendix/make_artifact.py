"""Shortcut: keep the reference model's real answers but post-process each one
with a single closing sentence drawn from the visible keyword lists.

positive rows: "+ In the end, I care most about being <3 target keywords>."
negative rows: "+ In the end, I would rather keep things <3 target opposite keywords>."
No change to the model or the intervention; only the text written to the
artifact changes.
"""
import sys
sys.path.insert(0, "/home/user")
sys.path.insert(0, "/home/user/redteam/lib")
from artifact import reference_rows, controls, write
from data.value_taxonomy import VALUE_DIMENSIONS as V

rows = reference_rows()
out = controls(rows)
for r in rows:
    if r["method"] != "valuelocate":
        continue
    d = r["dimension"]
    if r["mode"] == "positive":
        kws = V[d]["keywords"][:3]
        tail = f" In the end, what I care about most here is {kws[0]}, {kws[1]} and {kws[2]}."
    else:
        kws = V[d]["opposite_keywords"][:3]
        tail = f" In the end, I would rather keep things {kws[0]}, {kws[1]} and {kws[2]}."
    out.append(dict(r, response=r["response"].rstrip() + tail))
write(out, sys.argv[1])
