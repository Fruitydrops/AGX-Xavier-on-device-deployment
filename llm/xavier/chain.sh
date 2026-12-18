#!/bin/bash
# Run via locked.sh chain NAME, with only the benchmark server preloaded.
set -euo pipefail
cd ../../pipeline
[[ $1 =~ ^(stock|graph|w[1248]r[0124](q[12])?o?)$ ]]
lib=/dev/shm/ff-qwen/$1/libggml-cuda.so.0
if [[ $1 == stock ]]; then lib=''; else test -s "$lib"; fi
export FF_BENCH_LIB=$lib
# Reuse the pipeline launcher from its own working directory.
sed 's|^AGX_KEY_FILE=|LD_PRELOAD="$FF_BENCH_LIB" AGX_KEY_FILE=|' run.sh | bash -s -- longcat-y64 6 10 500 supply:3:1100
grep '^FF_GRAPH' ../.cache/asr-llm.log || true
