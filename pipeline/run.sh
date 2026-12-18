#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
case ${1:-} in
    --qwen-fast|--qwen-ordered|--qwen-stock) export FF_QWEN_BACKEND=${1#--qwen-}; shift ;;
esac
source ../services/qwen-backend.sh
case ${1:-} in
    --cb16) export M5_CODEBOOKS=16 FF_ZIP_STEPS=0; shift ;;
    vae-pcm|vae-late|vae-second|vae-both|vae-first)
        export FF_LC_RUNTIME=longcat-vae FF_LC_HALF_DECODER=1 FF_LONGCAT_PIPE=1 FF_ZIP_STEPS=0
        export FF_LC_VAE_MARKER=${1#vae-}; shift ;;
    longcat-y64) export FF_LC_RUNTIME=longcat-q8y64 FF_LC_HALF_DECODER=1 FF_LONGCAT_PIPE=1 FF_ZIP_STEPS=0; shift ;;
    longcat-half) export FF_LC_HALF_DECODER=1 FF_LONGCAT_PIPE=1 FF_ZIP_STEPS=0; shift ;;
    longcat) export FF_LONGCAT_PIPE=1 FF_ZIP_STEPS=0; shift ;;
    m5) export FF_ZIP_STEPS=0; shift ;;
    zip4|zip8) export FF_ZIP_STEPS=${1#zip}; shift ;;
    *) export FF_ZIP_STEPS=${FF_ZIP_STEPS:-4} ;;
esac
if [[ $FF_ZIP_STEPS == 0 && -z ${FF_LONGCAT_PIPE:-} && ! -d ../models/m5 ]]; then
    echo 'Restore archived models/m5 first.' >&2; exit 1
fi
stamp=$(date +%Y%m%d-%H%M%S)
mem(){ grep MemAvailable /proc/meminfo; }
exec > >(tee "results/$stamp.log") 2>&1
mem
k=$(mktemp);pids=()
cleanup(){ for p in "${pids[@]}"; do kill -CONT "$p" 2>/dev/null || true; kill "$p" 2>/dev/null || true; wait "$p" || true; done; rm -f "$k"; }
trap cleanup EXIT
openssl rand -hex 32 > "$k"
AGX_KEY_FILE=$k bash ../services/llm.sh > ../.cache/asr-llm.log 2>&1 & pids+=($!)
for i in {1..60}; do kill -0 "${pids[0]}"; if wget -q -T 1 -t 1 -O /dev/null http://127.0.0.1:8181/health; then break; fi; sleep 1; done
wget -q -T 1 -t 1 -O /dev/null http://127.0.0.1:8181/health
if [[ -n $qwen_lib ]]; then grep -Fq "$qwen_lib" "/proc/${pids[0]}/maps" || { echo 'Qwen backend not loaded' >&2; exit 1; }; fi
echo "Qwen backend: $FF_QWEN_BACKEND"
export BENCH_LLM_PID=${pids[0]}
export AGX_KEY_FILE=$k PYTHONPATH=../asr:../llm:../tts:../.tools/asr310:../.tools/m5-site OPENBLAS_NUM_THREADS=1
cd ../asr
timeout 1500 ../.venv/m5/bin/python -u ../pipeline/bench.py sense 6 "$stamp" "$@"
mem
