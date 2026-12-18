#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
ulimit -c 0
if [[ ${1:-} == quality ]]; then shift; exec bash ./quality.sh "$@"; fi
if [[ ${1:-} == chain ]]; then shift; exec bash ./chain.sh "$@"; fi
for variant in "$@"; do
    out=results/$(date +%Y%m%d-%H%M%S)-$variant
    unset LD_PRELOAD
    if [[ $variant != stock ]]; then
        lib=/dev/shm/ff-qwen/$variant/libggml-cuda.so.0
        test -f "$lib"
        export LD_PRELOAD=$lib
    fi
    echo "$out"
    "$HOME/runtimes/llama.cpp-b8500/build/bin/llama-bench" -m ../../../models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf -ngl 99 -fa 1 -t 8 -p 0 -n 64 -r 4 -o json > "$out.json" 2> "$out.log" || { tail -10 "$out.log"; exit 1; }
    unset LD_PRELOAD
    grep '^FF_' "$out.log" | tail -6 || true
    python3 -c 'import json,sys; a=json.load(open(sys.argv[1]))[0];print(a["avg_ts"],a["stddev_ts"],a.get("samples_ts"))' "$out.json"
done
