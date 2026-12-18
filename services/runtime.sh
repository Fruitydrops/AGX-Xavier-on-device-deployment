#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/.tools/http310:$PWD/.tools/asr310:$PWD/.tools/m5-site${FF_CONTRACT_PATH:+:$FF_CONTRACT_PATH}"
export OPENBLAS_NUM_THREADS=1
if (( $# == 0 )); then set -- -m ff_engine.server; fi
exec .venv/m5/bin/python -u "$@"
