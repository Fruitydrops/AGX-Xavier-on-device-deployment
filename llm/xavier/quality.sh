#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export AGX_KEY_FILE=$(mktemp)
export AGX_PORT=18181
trap 'if [[ -n ${pid:-} ]]; then kill "$pid" 2>/dev/null || true; wait "$pid" || true; fi; rm -f "$AGX_KEY_FILE"' EXIT
openssl rand -hex 32 > "$AGX_KEY_FILE"
for variant in "$@"; do
    case $variant in
        stock) lib= ;;
        ordered) lib=$PWD/../../.tools/qwen-ordered/libggml-cuda.so.0 ;;
        fast) lib=$PWD/../../.tools/qwen-fast/libggml-cuda.so.0 ;;
        *) exit 2 ;;
    esac
    out=results/$(date +%Y%m%d-%H%M%S)-quality-$variant
    LD_PRELOAD="$lib" bash ../../services/llm.sh > "$out.log" 2>&1 & pid=$!
    for i in {1..60}; do kill -0 "$pid"; if wget -q -T 1 -t 1 -O /dev/null http://127.0.0.1:$AGX_PORT/health; then break; fi; sleep 1; done
    if [[ -n $lib ]]; then grep -F "$(realpath "$lib")" /proc/$pid/maps >/dev/null; fi
    python3 quality.py "$out.jsonl"
    kill "$pid"; wait "$pid" || true; pid=
done
