#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source ./env.sh
src="$HOME/runtimes/llama.cpp-b8500"
# ggml-org/llama.cpp b8500: 342d6125bcda31f8bbda5df4a74afcf4b2d8c681
test -f "$src/CMakeLists.txt" || { echo "Missing source: $src"; exit 1; }
test -x "$CUDACXX" || { echo "Missing CUDA compiler: $CUDACXX"; exit 1; }
cmake --version
g++ --version
"$CUDACXX" --version
cmake -S "$src" -B "$src/build" -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=72 -DGGML_NATIVE=ON \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=ON -DLLAMA_OPENSSL=OFF
cmake --build "$src/build" --parallel "${JOBS:-6}" --target llama-bench llama-server
"$src/build/bin/llama-server" --list-devices
