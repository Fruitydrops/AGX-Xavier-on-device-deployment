#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
model=Qwen3-4B-Instruct-2507-Q4_K_M.gguf
bash tune.sh "$model" base -t 8 -fa on
bash tune.sh "$model" nofa -t 8 -fa off
bash tune.sh "$model" t2 -t 2 -fa on
GGML_CUDA_DISABLE_GRAPHS=1 bash tune.sh "$model" nograph -t 8 -fa on
bash tune.sh "$model" repeat -t 8 -fa on
bash tune.sh Qwen3-0.6B-Q8_0.gguf control -t 8 -fa on
