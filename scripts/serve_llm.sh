#!/usr/bin/env bash
# OpenAI-compatible local server for a backend of configs/backends.yaml (no DA hooks).
# Usage: scripts/serve_llm.sh <model_dir> <served_name> <port> [tp] [extra vllm serve args...]
set -euo pipefail
model="$1"; name="$2"; port="$3"; tp="${4:-1}"
exec vllm serve "$model" --served-model-name "$name" --port "$port" --host 127.0.0.1 \
    --tensor-parallel-size "$tp" --reasoning-parser qwen3 --language-model-only \
    --max-model-len 262144 --gpu-memory-utilization 0.9 --enable-prefix-caching "${@:5}"
