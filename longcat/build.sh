#!/bin/bash
# Input is a clean unpacked audio.cpp tree at the pinned revision.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
cd /dev/shm/lc2
export PATH=$HOME/Futureform/.tools/cmake-3.31.6/cmake/data/bin:/usr/local/cuda/bin:$PATH
patch -p1 < "$here/xavier.patch"
if [[ ${1:-} == y64 || ${1:-} == vae ]]; then python3 "$here/tile_q8.py"; fi
if [[ ${1:-} == vae ]]; then patch -p1 < "$here/vae-marker.patch"; fi
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DAUDIOCPP_BUILD_NATIVE_MODEL_MANAGER=OFF -DAUDIOCPP_MODEL_SET=custom -DAUDIOCPP_MODELS=longcat_audiodit2 -DENGINE_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=72 -DGGML_CUDA_FA=OFF -DGGML_CUDA_GRAPHS=OFF -DENGINE_ENABLE_CUDA_GRAPHS=OFF
cmake --build build --target audiocpp_cli -j7
