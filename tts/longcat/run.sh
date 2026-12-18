#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
ulimit -c 0
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1
if [[ ${5:-} == y64 ]]; then export FF_LC_RUNTIME=longcat-q8y64; fi
source ./runtime.sh
out=$(mktemp -d /dev/shm/lc-audio-XXXXXX)
echo "$out"
log="results/$(date +%Y%m%d-%H%M%S)-$1.log"
ref=${2:-S}
if [[ ${3:-} == half ]]; then export FF_LC_HALF_DECODER=1; fi
text='还能聊天，讲故事，'
if [[ $ref == L ]]; then text='还能聊天，讲故事，查天气，设提醒。';fi
"$bin" --family longcat_audiodit2 --task clon --model "$assets/longcat.gguf" --backend "$1" --threads 6 --session-option "weight_type=${4:-native}" --batch-text-file sentences.txt --voice-ref "$assets/$ref.wav" --reference-text "$text" --seed 1024 --out-dir "$out" --out-format pcm16 --log --metrics > "$log" 2>&1 || { tail -20 "$log"; exit 1; }
grep -E 'request\..*wall_ms|backend=|\.rtf=' "$log" | tail -28
ls "$out" | head
