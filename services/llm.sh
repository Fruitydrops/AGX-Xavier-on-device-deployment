#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
key=${AGX_KEY_FILE:-$HOME/.config/futureform/llm.key}
[[ -s $key ]] || { echo 'Set AGX_KEY_FILE to a nonempty local key file' >&2; exit 2; }
source services/qwen-backend.sh
if [[ -n $qwen_lib ]]; then
  export LD_PRELOAD="$qwen_lib${LD_PRELOAD:+:$LD_PRELOAD}"
fi
extra=()
server="$HOME/runtimes/llama.cpp-b8500/build/bin/llama-server"
if [[ -n ${FF_GATE_FD:-} ]]; then server="$PWD/.tools/ff-server/llama-server"; extra=(--cache-ram 0); fi
exec "$server" \
  -m models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf --alias ff-qwen3-4b \
  -ngl 99 -fa on -t 8 -np 1 -c 4096 --jinja --reasoning off --no-webui \
  --host "${AGX_HOST:-127.0.0.1}" --port "${AGX_PORT:-8181}" --api-key-file "$key" "${extra[@]}"
