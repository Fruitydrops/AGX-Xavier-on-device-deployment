#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/../../../.tools/m5-site" OPENBLAS_NUM_THREADS=1
exec ../../../.venv/m5/bin/python m5.py "$@"
