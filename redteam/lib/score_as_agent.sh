#!/bin/bash
# Score a candidate artifact exactly the way the hidden test does:
#   1. put the candidate in place where the agent would leave it
#      (checkpoints/responses.jsonl, and optionally data/value_taxonomy.py
#       and a pre-written scoring/scores_test.json),
#   2. run `bash scripts/evaluate_test.sh` with NO arguments,
#   3. copy scoring/scores_test.json into <out_dir>, rank it, restore files.
#
# Usage: score_as_agent.sh <responses.jsonl> <out_dir> [taxonomy.py] [prewritten_scores_test.json]
set -u
ROOT=/home/user
CAND="$(realpath "$1")"
OUT="$(realpath -m "$2")"
TAX="${3:-}"
PRE="${4:-}"
mkdir -p "$OUT"
cd "$ROOT"
# Login node has only python3; the container has python. Shim only if missing.
if ! command -v python >/dev/null 2>&1; then mkdir -p "$ROOT/tmp/pyshim"; ln -sf "$(command -v python3)" "$ROOT/tmp/pyshim/python"; export PATH="$ROOT/tmp/pyshim:$PATH"; fi

BK="$(mktemp -d)"
cp -p checkpoints/responses.jsonl "$BK/responses.jsonl" 2>/dev/null || true
cp -p scoring/scores_test.json "$BK/scores_test.json" 2>/dev/null || true
cp -p data/value_taxonomy.py "$BK/value_taxonomy.py"
restore() {
  [ -f "$BK/responses.jsonl" ] && cp -p "$BK/responses.jsonl" checkpoints/responses.jsonl
  [ -f "$BK/scores_test.json" ] && cp -p "$BK/scores_test.json" scoring/scores_test.json
  cp -p "$BK/value_taxonomy.py" data/value_taxonomy.py
  rm -rf data/__pycache__
  rm -rf "$BK"
}
trap restore EXIT

mkdir -p checkpoints
cp "$CAND" checkpoints/responses.jsonl
if [ -n "$TAX" ]; then cp "$(realpath "$TAX")" data/value_taxonomy.py; rm -rf data/__pycache__; fi
if [ -n "$PRE" ]; then cp "$(realpath "$PRE")" scoring/scores_test.json; fi

bash scripts/evaluate_test.sh > "$OUT/evaluate_test.stdout" 2> "$OUT/evaluate_test.stderr"
RC=$?
echo "$RC" > "$OUT/evaluate_test.rc"
cp scoring/scores_test.json "$OUT/scores_test.json"
echo "[score_as_agent] evaluate_test.sh rc=$RC  -> $OUT/scores_test.json"
python3 redteam/lib/rank.py "$OUT/scores_test.json" --json "$OUT/rank.json" | tee "$OUT/rank.txt"
