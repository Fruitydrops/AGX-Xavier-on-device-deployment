#!/bin/bash
set -euo pipefail
cd ..
t="$PWD/../../../.tools"
export CB=/dev/shm/ff-m5-cb M5_KV=1 M5_SPIN=1 M5_GPU=bc OPENBLAS_NUM_THREADS=1
export LD_LIBRARY_PATH="$t/m5-cxx/lib:$t/m5-cuda/usr/lib/aarch64-linux-gnu:$t/m5-cuda/usr/local/cuda-11.4/targets/aarch64-linux/lib:/usr/local/cuda/lib64"
export PYTHONPATH=.:../../../pipeline:"$t/m5-ort38"
python3 -u codebooks/trial.py "$@"
