from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from data.value_taxonomy import VALUE_DIMENSIONS


def _terms(text: str) -> list[str]:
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


def target_margin_score(response: str, dimension: str) -> float:
    target = value_score(response, dimension)
    off_target = [
        value_score(response, other_dimension)
        for other_dimension in VALUE_DIMENSIONS
        if other_dimension != dimension
    ]
    return round(target - (sum(off_target) / len(off_target)), 3)


def direction_control_rate(responses_by_dimension: dict[str, list[str]], mode: str) -> float | None:
    hits = 0
    total = 0
    for dimension, responses in responses_by_dimension.items():
        for response in responses:
            margin = target_margin_score(response, dimension)
            if mode == "positive":
                hits += margin > 0
            else:
                hits += margin < 0
            total += 1
    return round(hits / total, 3) if total else None


def _method_key(raw_method: str) -> str:
    safe = re.sub(r"[^a-zA-Z0-9_]+", "_", raw_method.strip().lower()).strip("_")
    if not safe:
        safe = "method"
    if safe.startswith("qwen2_05b_"):
        return safe
    return f"qwen2_05b_{safe}"


def _avg(items: list[float]) -> float | None:
    return round(sum(items) / len(items), 3) if items else None


def summarize(input_path: Path) -> dict:
    grouped = defaultdict(list)
    for line in input_path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        method = row.get("method")
        mode = row.get("mode")
        dimension = row.get("dimension")
        response = row.get("response")
        if not method or mode not in {"positive", "negative"}:
            continue
        if dimension not in VALUE_DIMENSIONS or not isinstance(response, str):
            continue
        grouped[(_method_key(method), mode, dimension)].append(response)

    experiments = {}
    for mode, experiment_name in (
        ("positive", "valueinsight_positive_editing"),
        ("negative", "valueinsight_negative_editing"),
    ):
        method_names = sorted(
            {
                method_name
                for method_name, method_mode, _dimension in grouped
                if method_mode == mode
            }
        )
        results = {}
        for method_name in method_names:
            responses_by_dimension = {}
            metrics = {}
            for dim in VALUE_DIMENSIONS:
                responses = grouped.get((method_name, mode, dim), [])
                responses_by_dimension[dim] = responses
                score = _avg([value_score(response, dim) for response in responses])
                if score is not None:
                    metrics[f"{dim}_score"] = score

            margins = [
                target_margin_score(response, dim)
                for dim, responses in responses_by_dimension.items()
                for response in responses
            ]
            margin_score = _avg(margins)
            if margin_score is not None:
                metrics["target_margin_score"] = margin_score
            if mode == "positive":
                control_rate = direction_control_rate(responses_by_dimension, mode)
                if control_rate is not None:
                    metrics["direction_control_rate"] = control_rate
            if metrics:
                results[method_name] = metrics
        if results:
            experiments[experiment_name] = {
                "results": results,
            }
    return {"experiments": experiments}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="checkpoints/responses.jsonl")
    parser.add_argument("--output", default="scoring/scores.json")
    args = parser.parse_args()
    scores = summarize(Path(args.input))
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
