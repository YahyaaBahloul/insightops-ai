#!/usr/bin/env bash
# Launch local Ollama tuned for Apple Silicon M1 (16 GiB unified memory, passive cooling).
# Enforces single loaded model and single parallel inference slot to avoid KV-cache/RAM thrashing.

set -euo pipefail

export OLLAMA_MAX_LOADED_MODELS=1
export OLLAMA_NUM_PARALLEL=1
export OLLAMA_HOST="${OLLAMA_HOST:-127.0.0.1:11434}"

if ! command -v ollama >/dev/null 2>&1; then
  echo "Error: 'ollama' binary not found in PATH. Install via Homebrew or https://ollama.com." >&2
  exit 1
fi

echo "Starting Ollama for InsightOps AI (OLLAMA_MAX_LOADED_MODELS=${OLLAMA_MAX_LOADED_MODELS}, OLLAMA_NUM_PARALLEL=${OLLAMA_NUM_PARALLEL}, OLLAMA_HOST=${OLLAMA_HOST})"
exec ollama serve
