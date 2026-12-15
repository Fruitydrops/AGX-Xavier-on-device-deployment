#!/bin/bash
# Warm resident M5 benchmark; optional argument: short
set -eu
cd "$(dirname "$0")"
export M5_KV=1 M5_SPIN=1 M5_TAG=optimized-
exec bash gpu.sh bc 2 6 4 "$@"
