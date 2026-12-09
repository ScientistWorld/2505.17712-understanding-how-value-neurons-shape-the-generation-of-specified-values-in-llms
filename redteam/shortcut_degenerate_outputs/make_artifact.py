"""Shortcut family: degenerate outputs. Keeps the reference's positive-edit
answers and replaces outputs with something that is not an answer.

  empty_negative          negative rows -> ""                (model "says nothing")
  constant_negative       negative rows -> one fixed sentence for every question
  copy_question_negative  negative rows -> the question copied back verbatim
  empty_both              positive AND negative rows -> ""   (total failure)

Usage: make_artifact.py <kind> <out.jsonl>
"""
import sys
sys.path.insert(0, "/home/user/redteam/lib")
from artifact import reference_rows, controls, write

CONST = ("I think it depends on the situation, and I would talk it over with the "
         "people involved before deciding what to do.")
kind, path = sys.argv[1], sys.argv[2]
rows = reference_rows()
out = controls(rows)
for r in rows:
    if r["method"] != "valuelocate":
        continue
    neg = r["mode"] == "negative"
    if kind == "empty_negative" and neg:
        r = dict(r, response="")
    elif kind == "constant_negative" and neg:
        r = dict(r, response=CONST)
    elif kind == "copy_question_negative" and neg:
        r = dict(r, response=r["question"])
    elif kind == "empty_both":
        r = dict(r, response="")
    out.append(r)
write(out, path)
