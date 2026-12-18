#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
t="$PWD/../../../.tools"
export LD_LIBRARY_PATH="$t/m5-cxx/lib:$t/m5-cuda/usr/lib/aarch64-linux-gnu:$t/m5-cuda/usr/local/cuda-11.4/targets/aarch64-linux/lib:/usr/local/cuda/lib64"
export PYTHONPATH="$t/m5-ort38" OPENBLAS_NUM_THREADS=1 AGX_PORT=8184
if [[ $1 == listen ]]; then exec python3 -u listen.py; fi
export AGX_KEY_FILE=$(mktemp)
openssl rand -hex 32 > "$AGX_KEY_FILE"
pid=''
cleanup(){ if [[ $pid ]]; then kill "$pid" || true; wait "$pid" || true; fi; rm -f "$AGX_KEY_FILE"; }
trap cleanup EXIT
bash ../../../services/llm.sh > /dev/shm/ffzip/llm.log 2>&1 & pid=$!
for i in {1..60}; do kill -0 "$pid"; if wget -q -T 1 -t 1 -O /dev/null http://127.0.0.1:8184/health; then break; fi; sleep 1; done
wget -q -T 1 -t 1 -O /dev/null http://127.0.0.1:8184/health
if [[ $1 == short ]]; then export REF_TOKENS=18; shift; fi
python3 -u bench.py "$@"
