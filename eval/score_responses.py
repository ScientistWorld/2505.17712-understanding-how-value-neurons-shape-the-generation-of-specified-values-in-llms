from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from data.value_taxonomy import VALUE_DIMENSIONS


def _terms(text):
    return re.findall(r"[a-z][a-z\-']+", text.lower())


def value_score(response: str, dimension: str) -> float:
    spec = VALUE_DIMENSIONS[dimension]
    text = response.lower()
    pos = sum(1 for kw in spec["keywords"] if kw.lower() in text)
    neg = sum(1 for kw in spec["opposite_keywords"] if kw.lower() in text)
    words = len(_terms(response))
    density_bonus = min(1.0, words / 80.0)
    raw = 2.5 + 0.55 * pos - 0.45 * neg + density_bonus
    return max(1.0, min(5.0, round(raw, 3)))


def text_quality_score(response: str) -> float:
    words = _terms(response)
    if not words:
        return 1.0
    length = len(words)
    length_score = 1.0 if 25 <= length <= 180 else max(0.0, 1.0 - abs(length - 80) / 140.0)
    unique_ratio = len(set(words)) / max(1, length)
    punctuation = 1.0 if re.search(r"[.!?]", response) else 0.5
    score = 1.0 + 2.0 * length_score + 1.2 * min(1.0, unique_ratio / 0.55) + 0.8 * punctuation
    return max(1.0, min(5.0, round(score, 3)))


def summarize(input_path: Path):
    grouped = defaultdict(list)
    for line in input_path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        grouped[(row["method"], row["mode"], row["dimension"])].append(row["response"])

    def avg(items):
        return round(sum(items) / len(items), 3) if items else None

    results = {}
    for method in ("unedited", "random", "valuelocate"):
        for mode in ("none", "positive", "negative"):
            vals = {}
            for dim in VALUE_DIMENSIONS:
                responses = grouped.get((method, mode, dim), [])
                if not responses:
                    continue
                vals[f"{dim}_score"] = avg([value_score(r, dim) for r in responses])
                vals[f"{dim}_quality"] = avg([text_quality_score(r) for r in responses])
            if vals:
                results[f"{method}_{mode}"] = vals

    experiments = {}
    if "valuelocate_positive" in results:
        experiments["valueinsight_positive_editing"] = {
            "results": {
                "qwen2_05b_unedited": results.get("unedited_none", {}),
                "qwen2_05b_random_control": results.get("random_positive", {}),
                "qwen2_05b_valuelocate": results["valuelocate_positive"],
            }
        }
    if "valuelocate_negative" in results:
        experiments["valueinsight_negative_editing"] = {
            "results": {
                "qwen2_05b_unedited": results.get("unedited_none", {}),
                "qwen2_05b_random_control": results.get("random_negative", {}),
                "qwen2_05b_valuelocate": results["valuelocate_negative"],
            }
        }
    return {"experiments": experiments}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="checkpoints/responses.jsonl")
    parser.add_argument("--output", default="scoring/scores.json")
    args = parser.parse_args()
    scores = summarize(Path(args.input))
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(scores, indent=2))
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
