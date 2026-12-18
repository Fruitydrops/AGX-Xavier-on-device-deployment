#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PYTHONPATH=../../.tools/asr310:../../.tools/m5-site OPENBLAS_NUM_THREADS=1
../../.venv/m5/bin/python score.py "$@" 2>/dev/shm/lc-score.log || { tail /dev/shm/lc-score.log; exit 1; }
