#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
key=${AGX_KEY_FILE:-$HOME/.config/futureform/llm.key}
[[ -s $key ]] || { echo 'Set AGX_KEY_FILE to a nonempty local key file' >&2; exit 2; }
if [[ ${FF_QWEN_ORDERED:-0} == 1 ]]; then
  lib="$PWD/.tools/qwen-ordered/libggml-cuda.so.0"
  [[ -s $lib ]] || { echo 'Missing Qwen SM72 ordered runtime' >&2; exit 2; }
  export LD_PRELOAD="$lib${LD_PRELOAD:+:$LD_PRELOAD}"
fi
exec "$HOME/runtimes/llama.cpp-b8500/build/bin/llama-server" \
  -m models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf --alias ff-qwen3-4b \
  -ngl 99 -fa on -t 8 -np 1 -c 4096 --jinja --reasoning off --no-webui \
  --host "${AGX_HOST:-127.0.0.1}" --port "${AGX_PORT:-8181}" --api-key-file "$key"
