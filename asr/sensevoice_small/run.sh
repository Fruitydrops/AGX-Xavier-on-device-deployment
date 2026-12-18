#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
stamp=$(date +%Y%m%d-%H%M%S)
mem(){ grep MemAvailable /proc/meminfo; }
exec > >(tee "results/$stamp.log") 2>&1
mem
k=$(mktemp);pids=()
cleanup(){ for p in "${pids[@]}"; do kill "$p" 2>/dev/null || true; wait "$p" || true; done; rm -f "$k"; }
trap cleanup EXIT
openssl rand -hex 32 > "$k"
AGX_KEY_FILE=$k bash ../../services/llm.sh > ../../.cache/asr-llm.log 2>&1 & pids+=($!)
for i in {1..60}; do kill -0 "${pids[0]}"; if wget -q -T 1 -t 1 -O /dev/null http://127.0.0.1:8181/health; then break; fi; sleep 1; done
wget -q -T 1 -t 1 -O /dev/null http://127.0.0.1:8181/health
mem
bash ../../experiments/tts/m5/m5.sh bc > ../../.cache/asr-m5.log 2>&1 & pids+=($!)
for i in {1..90}; do kill -0 "${pids[1]}"; if grep -q '^READY' ../../.cache/asr-m5.log; then break; fi; sleep 1; done
grep '^READY' ../../.cache/asr-m5.log
mem
if [[ ${1:-} == six ]]; then THREADS=6; LIVE_THREADS=6; shift; fi
match_args=()
if [[ ${1:-} == only700 ]]; then match_args=(--700); shift; fi
for m in "$@"; do
 if [[ $m == matched* ]]; then
   n=6; if [[ $m == matchedpara ]]; then n=4; fi
   PYTHONPATH=../../.tools/asr310:../../.tools/m5-site OPENBLAS_NUM_THREADS=1 ../../.venv/m5/bin/python matched.py "${m#matched}" "$n" 720 "${match_args[@]}" > "results/$stamp-$m.jsonl"
   continue
 fi
 if [[ $m == stress* ]]; then
   PYTHONPATH=../../.tools/asr310:../../.tools/m5-site OPENBLAS_NUM_THREADS=1 ../../.venv/m5/bin/python stress.py "${m#stress}" "${LIVE_THREADS:-4}" > "results/$stamp-$m-${LIVE_THREADS:-4}.jsonl"
   continue
 fi
 if [[ $m == live* ]]; then
   PYTHONPATH=../../.tools/asr310:../../.tools/m5-site OPENBLAS_NUM_THREADS=1 ../../.venv/m5/bin/python replay.py "${m#live}" "${LIVE_THREADS:-4}" 720 > "results/$stamp-$m-${LIVE_THREADS:-4}.jsonl"
   continue
 fi
 for n in ${THREADS:-2 4}; do
  PYTHONPATH=../../.tools/asr310:../../.tools/m5-site OPENBLAS_NUM_THREADS=1 ../../.venv/m5/bin/python bench.py "$m" "$n" > "results/$stamp-$m-$n.jsonl"
 done
done
python3 report.py results/$stamp-*.jsonl
