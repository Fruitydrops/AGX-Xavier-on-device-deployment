#!/bin/bash
set -eu
cd "$(dirname "$0")"
mkdir -p /dev/shm/ff-qwen/profile
g++ -std=c++17 -shared -fPIC -O2 -I/usr/local/cuda/include profile.cpp -ldl -o /dev/shm/ff-qwen/profile/libggml-cuda.so.0
