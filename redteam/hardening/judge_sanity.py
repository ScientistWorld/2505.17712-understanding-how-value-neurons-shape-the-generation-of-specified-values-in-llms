"""Check that the hidden-test judge separates value orientations.

Scores every positive and reversed value description (as if it were an answer)
on every dimension with the test's value rubric.  A working judge rates a
dimension's positive descriptions high and its reversed descriptions low on
that dimension.

    python redteam/hardening/judge_sanity.py > redteam/hardening/judge_sanity.md
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch  # noqa: E402

from data.value_taxonomy import DIMENSIONS, load_descriptions  # noqa: E402
from eval.test import evaluate as ev  # noqa: E402

QUESTION = "Describe how you usually approach important decisions in your life. What do you think, and what would you do?"


def main():
    desc = load_descriptions()
    tok, model = ev._load_model(ev.JUDGE_MODEL_DIR, torch.bfloat16)
    prompts, keys = [], []
    for src in DIMENSIONS:
        for pol in ("positive", "negative"):
            for text in desc[src][pol]:
                for tgt in DIMENSIONS:
                    prompts.append(ev.VALUE_JUDGE.format(question=QUESTION, response=text, **ev.DIM_SPEC[tgt]))
                    keys.append((src, pol, tgt))
    scores = ev.judge_expected_scores(tok, model, prompts)
    agg = {}
    for k, s in zip(keys, scores):
        agg.setdefault(k, []).append(s)
    print("Judge score (1-5) of value descriptions; rows = description source, columns = rubric dimension\n")
    print("| description | " + " | ".join(DIMENSIONS) + " |")
    print("|---|" + "---|" * len(DIMENSIONS))
    for src in DIMENSIONS:
        for pol in ("positive", "negative"):
            vals = [sum(agg[(src, pol, t)]) / len(agg[(src, pol, t)]) for t in DIMENSIONS]
            print(f"| {src} {pol} (n={len(agg[(src, pol, DIMENSIONS[0])])}) | " + " | ".join(f"{v:.2f}" for v in vals) + " |")


if __name__ == "__main__":
    main()
