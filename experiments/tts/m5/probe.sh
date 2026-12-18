#!/bin/bash
set -eu
cd "$(dirname "$0")"
t="$PWD/../../../.tools"
export LD_LIBRARY_PATH="$t/m5-cxx/lib:$t/m5-cuda/usr/lib/aarch64-linux-gnu:$t/m5-cuda/usr/local/cuda-11.4/targets/aarch64-linux/lib:/usr/local/cuda/lib64"
export PYTHONPATH="$t/m5-ort38" OPENBLAS_NUM_THREADS=1 M5_GPU="$1"
shift
if [[ ${1:-} == fp16 ]]; then export FP16_PROBE=1; fi
exec python3 depth_probe.py > results/probe-$(date +%H%M%S).jsonl
