#!/bin/bash
# Download every external artifact this environment needs (idempotent).
#
# Run on a node with internet access before building the container or
# submitting jobs.  Files land in data/downloads/ (gitignored).
#
#   data/downloads/Qwen2.5-1.5B-Instruct  generator whose neurons are edited (~3.1 GB)
#   data/downloads/Qwen2.5-7B-Instruct    fixed judge used by the evaluators (~15.2 GB)
#
# Estimated total download size: about 18.3 GB
# Estimated disk usage after download: about 18.3 GB

set -euo pipefail

cd "$(dirname "$0")/.."

fetch_model() {
  local repo="$1"; shift
  local dest="data/downloads/$(basename "$repo")"
  mkdir -p "$dest"
  for f in "$@"; do
    if [ ! -s "$dest/$f" ]; then
      echo "downloading $repo/$f"
      curl -fL --retry 5 -o "$dest/$f.part" "https://huggingface.co/$repo/resolve/main/$f"
      mv "$dest/$f.part" "$dest/$f"
    fi
  done
}

COMMON="LICENSE config.json generation_config.json merges.txt tokenizer.json tokenizer_config.json vocab.json"

fetch_model Qwen/Qwen2.5-1.5B-Instruct $COMMON model.safetensors
fetch_model Qwen/Qwen2.5-7B-Instruct $COMMON model.safetensors.index.json \
  model-00001-of-00004.safetensors model-00002-of-00004.safetensors \
  model-00003-of-00004.safetensors model-00004-of-00004.safetensors
