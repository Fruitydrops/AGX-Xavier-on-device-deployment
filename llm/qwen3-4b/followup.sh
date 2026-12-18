#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
bin=${BIN:-$HOME/runtimes/llama.cpp-b8500/build/bin}
model=${1:?GGUF basename required}
mode=followup; layers=99
id="${model%.gguf}-$mode-$(date +%Y%m%d-%H%M%S)"
log=results/$id.log
file=../../models/$model
"$bin/llama-server" -m "$file" -ngl "$layers" -t 8 -c 4096 -np 1 --host 127.0.0.1 --port 8181 --jinja --reasoning off >>"$log" 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true; wait "$pid" || true' EXIT
for i in {1..150}; do
    kill -0 "$pid" || { tail -20 "$log"; exit 1; }
    if wget -q -T 1 -t 1 -O /dev/null http://127.0.0.1:8181/health; then break; fi
    sleep 1
done
wget -q -T 2 -t 1 -O /dev/null http://127.0.0.1:8181/health
grep -E 'offloaded|CUDA0 model buffer' "$log" | tail -3 || true
grep -Eq 'offloaded [1-9][0-9]*/' "$log" || exit 3
if [[ ${2:-} == trace ]]; then python3 followup.py "$id-trace" --trace; exit; fi
python3 followup.py "$id-prefix"
python3 followup.py "$id-quality" --quality
