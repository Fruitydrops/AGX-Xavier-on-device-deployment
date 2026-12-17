#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ${1:-} == --cb16 ]]; then export M5_CODEBOOKS=16; shift; fi
if [[ ${1:-} == zip4 || ${1:-} == zip8 ]]; then export FF_ZIP_STEPS=${1#zip}; shift; fi
stamp=$(date +%Y%m%d-%H%M%S)
mem(){ grep MemAvailable /proc/meminfo; }
exec > >(tee "results/$stamp.log") 2>&1
mem
k=$(mktemp);pids=()
cleanup(){ for p in "${pids[@]}"; do kill -CONT "$p" 2>/dev/null || true; kill "$p" 2>/dev/null || true; wait "$p" || true; done; rm -f "$k"; }
trap cleanup EXIT
openssl rand -hex 32 > "$k"
AGX_KEY_FILE=$k bash ../services/llm.sh > ../.cache/asr-llm.log 2>&1 & pids+=($!)
for i in {1..60}; do kill -0 "${pids[0]}"; if wget -q -T 1 -t 1 -O /dev/null http://127.0.0.1:8181/health; then break; fi; sleep 1; done
wget -q -T 1 -t 1 -O /dev/null http://127.0.0.1:8181/health
export BENCH_LLM_PID=${pids[0]}
export AGX_KEY_FILE=$k PYTHONPATH=../asr:../llm:../tts:../.tools/asr310:../.tools/m5-site OPENBLAS_NUM_THREADS=1
cd ../asr
timeout 1500 ../.venv/m5/bin/python -u ../pipeline/bench.py sense 6 "$stamp" "$@"
mem
