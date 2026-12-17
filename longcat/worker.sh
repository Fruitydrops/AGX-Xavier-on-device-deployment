#!/bin/bash
set -eu
cd /dev/shm/lc2
export FF_LONGCAT_PIPE=1 OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1
ulimit -c 0
exec build/bin/audiocpp_cli --family longcat_audiodit2 --task clon --model /dev/shm/longcat.gguf --backend cuda --threads 6 --voice-ref /dev/shm/ffzip/S.wav --reference-text '还能聊天，讲故事，' --seed 1024 --text '你好。' 3>&1 1>&2
