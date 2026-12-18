#!/bin/bash
set -eu
cd "$(dirname "$0")"
source ./runtime.sh
export FF_LONGCAT_PIPE=1 OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1
ulimit -c 0
exec "$bin" --family longcat_audiodit2 --task clon --model "$assets/longcat.gguf" --backend cuda --threads 6 --voice-ref "$assets/S.wav" --reference-text '还能聊天，讲故事，' --seed 1024 --text '你好。' 3>&1 1>&2
