#!/bin/bash
set -eu
cd "$(dirname "$0")"
if [[ ${FF_LONGCAT_PIPE:-} == 1 ]]; then exec bash ../tts/longcat/worker.sh; fi
t="$PWD/../.tools"
export LD_LIBRARY_PATH="$t/m5-cxx/lib:$t/m5-cuda/usr/lib/aarch64-linux-gnu:$t/m5-cuda/usr/local/cuda-11.4/targets/aarch64-linux/lib:/usr/local/cuda/lib64"
export PYTHONPATH="$t/m5-ort38" OPENBLAS_NUM_THREADS=1 M5_GPU="$1"
shift
export M5_KV=1 M5_SPIN=1
if [[ ${FF_ZIP_STEPS:-4} != 0 ]]; then
    export FF_ZIP_ROOT="$PWD/../models/zipvoice"
    export PYTHONPATH="$PYTHONPATH:$t/zipvoice"
    exec python3 -u ../experiments/tts/zipvoice/zipworker.py "${FF_ZIP_STEPS:-4}"
fi
exec python3 -u ../experiments/tts/m5/worker.py "$@"
