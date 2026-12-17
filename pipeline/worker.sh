#!/bin/bash
set -eu
cd "$(dirname "$0")"
t="$PWD/../.tools"
export LD_LIBRARY_PATH="$t/m5-cxx/lib:$t/m5-cuda/usr/lib/aarch64-linux-gnu:$t/m5-cuda/usr/local/cuda-11.4/targets/aarch64-linux/lib:/usr/local/cuda/lib64"
export PYTHONPATH=../tts:"$t/m5-ort38" OPENBLAS_NUM_THREADS=1 M5_GPU="$1"
shift
export M5_KV=1 M5_SPIN=1
if [[ -n ${FF_ZIP_STEPS:-} ]]; then
    export PYTHONPATH="$PYTHONPATH:/dev/shm/ffzip"
    exec python3 -u ../zipbench/zipworker.py "$FF_ZIP_STEPS"
fi
exec python3 -u worker.py "$@"
