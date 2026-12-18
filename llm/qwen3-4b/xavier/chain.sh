#!/bin/bash
# Run via locked.sh chain NAME, with only the benchmark server preloaded.
set -euo pipefail
cd ../../../pipeline
export FF_QWEN_BACKEND=$1
bash run.sh longcat-y64 6 10 500 supply:3:1100
grep '^FF_GRAPH' ../.cache/asr-llm.log || true
