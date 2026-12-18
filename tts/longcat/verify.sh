#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PYTHONPATH=../../.tools/asr310:../../.tools/m5-site OPENBLAS_NUM_THREADS=1
../../.venv/m5/bin/python fullscore.py "$1" 2>/dev/shm/lc-asr.log || { tail /dev/shm/lc-asr.log; exit 1; }
cd ../../pipeline
python3 compare_delivery.py 20261217-202149 20261217-205849 20261217-210144 "$1" > ../tts/longcat/results/"$1"-compare.txt
grep -E '^cut|^ttfw |^T[36] |^stable |^LC ' ../tts/longcat/results/"$1"-compare.txt
