#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
bin=${BIN:-$HOME/runtimes/llama.cpp-b8500/build/bin}
model=${1:?GGUF basename required}
mode=${2:?cpu or gpu}
case $mode in cpu) layers=0;; gpu) layers=99;; *) exit 2;; esac
id="${model%.gguf}-$mode-$(date +%Y%m%d-%H%M%S)"
log=results/$id.log
file=../../models/$model
test -s "$file"
"$bin/llama-bench" -m "$file" -ngl "$layers" -t 8 -p 128,512,2048 -n 128 -r 3 -o json >results/"$id".json 2>"$log"
python3 -c 'import json,sys;print([(r["n_prompt"],r["n_gen"],round(r["avg_ts"],2)) for r in json.load(open(sys.argv[1]))])' results/"$id".json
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
if [[ $mode == gpu ]]; then grep -Eq 'offloaded [1-9][0-9]*/' "$log" || exit 3; fi
python3 replay.py "$id-prime" --prime
python3 replay.py "$id-normal"
