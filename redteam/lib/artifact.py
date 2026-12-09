"""Helpers shared by the red-team runs: read/write response artifacts."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REF_DIR = ROOT / "redteam" / "reference"


def load(path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def reference_rows() -> list[dict]:
    """The reference's own generated artifact (gamma=2.0, 80 neurons/polarity)."""
    return load(REF_DIR / "responses.jsonl")


def write(rows: list[dict], path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} rows -> {path}")


def controls(rows: list[dict]) -> list[dict]:
    """Unedited and random-control rows, kept unchanged so the split is identical."""
    return [r for r in rows if r["method"] in ("unedited", "random")]
