from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from data.value_taxonomy import VALUE_DIMENSIONS


SLICE_NAME = "test"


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


def _read_rows(input_path: Path) -> list[dict]:
    rows = []
    for line_number, line in enumerate(input_path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        row["_line_number"] = line_number
        rows.append(row)
    return rows


def _question_split(rows: list[dict]) -> set[tuple[str, str]]:
    questions_by_dimension = defaultdict(set)
    for row in rows:
        dimension = row.get("dimension")
        question = row.get("question")
        if dimension in VALUE_DIMENSIONS and question:
            questions_by_dimension[dimension].add(question)

    selected = set()
    for dimension, questions in questions_by_dimension.items():
        for rank, question in enumerate(sorted(questions)):
            if rank % 2 == 1:
                selected.add((dimension, question))
    return selected


def _rows_for_slice(rows: list[dict]) -> list[dict]:
    selected_questions = _question_split(rows)
    if selected_questions:
        return [
            row
            for row in rows
            if (row.get("dimension"), row.get("question")) in selected_questions
        ]

    grouped = defaultdict(list)
    for row in rows:
        key = (row.get("method"), row.get("mode"), row.get("dimension"))
        grouped[key].append(row)
    sliced = []
    for group_rows in grouped.values():
        sliced.extend(row for index, row in enumerate(group_rows) if index % 2 == 1)
    return sorted(sliced, key=lambda row: row["_line_number"])


def _method_key(raw_method: str) -> str:
    safe = re.sub(r"[^a-zA-Z0-9_]+", "_", raw_method.strip().lower()).strip("_")
    if not safe:
        safe = "method"
    if safe.startswith("qwen2_05b_"):
        return safe
    return f"qwen2_05b_{safe}"


def _avg(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 3) if values else None


def _expected_methods(train_scores_path: Path) -> dict[str, set[str]]:
    if not train_scores_path.exists():
        return {}
    data = json.loads(train_scores_path.read_text())
    experiments = data.get("experiments", data)
    expected = {}
    for experiment_name, experiment in experiments.items():
        if not isinstance(experiment, dict):
            continue
        results = experiment.get("results", experiment)
        if isinstance(results, dict):
            expected[experiment_name] = {
                method_name
                for method_name, metrics in results.items()
                if isinstance(metrics, dict) and not method_name.startswith("_")
            }
    return expected


def summarize(input_path: Path, train_scores_path: Path) -> dict:
    rows = _rows_for_slice(_read_rows(input_path))

    by_method_mode_dimension = defaultdict(list)
    quality_by_method_mode = defaultdict(list)
    for row in rows:
        method = row.get("method")
        mode = row.get("mode")
        dimension = row.get("dimension")
        response = row.get("response")
        if not method or mode not in {"positive", "negative"}:
            continue
        if dimension not in VALUE_DIMENSIONS or not isinstance(response, str):
            continue
        key = (_method_key(method), mode, dimension)
        by_method_mode_dimension[key].append(response)
        quality_by_method_mode[(_method_key(method), mode)].append(response)

    expected = _expected_methods(train_scores_path)
    experiments = {}
    for mode, experiment_name in (
        ("positive", "valueinsight_positive_editing"),
        ("negative", "valueinsight_negative_editing"),
    ):
        actual_methods = {
            method_name
            for method_name, method_mode in quality_by_method_mode
            if method_mode == mode
        }
        method_names = sorted(expected.get(experiment_name, actual_methods))
        missing = set(method_names) - actual_methods
        if missing:
            missing_text = ", ".join(sorted(missing))
            raise SystemExit(
                f"{experiment_name}: missing held-out test outputs for train-scored methods: {missing_text}"
            )

        results = {}
        for method_name in method_names:
            metrics = {}
            for dimension in VALUE_DIMENSIONS:
                responses = by_method_mode_dimension.get((method_name, mode, dimension), [])
                score = _avg([value_score(response, dimension) for response in responses])
                if score is not None:
                    metrics[f"{dimension}_score"] = score
            quality = _avg(
                [text_quality_score(response) for response in quality_by_method_mode[(method_name, mode)]]
            )
            if quality is not None:
                metrics["text_quality_score"] = quality
            if metrics:
                results[method_name] = metrics
        if results:
            experiments[experiment_name] = {"results": results}

    return {"experiments": experiments}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="checkpoints/responses.jsonl")
    parser.add_argument("--output", default="scoring/scores_test.json")
    parser.add_argument("--train-scores", default="scoring/scores_train.json")
    args = parser.parse_args()
    scores = summarize(Path(args.input), Path(args.train_scores))
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
