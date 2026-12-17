#!/bin/bash
set -eu
cd "$(dirname "$0")"
export M5_CODEBOOKS=16  # historical weight/placement controls
for tag in "$@"; do
 export M5_TAG="$tag-" M5_PIN=0 M5_SPIN=0 M5_KV=0 depth=6
 case "$tag" in *spin*) export M5_SPIN=1;; esac
 case "$tag" in *kv*) export M5_KV=1;; esac
 case "$tag" in *four*) depth=4;; *seven*) depth=7;; esac
 case "$tag" in pin-*) export M5_PIN=1;; esac
 args=()
 case "$tag" in *short*) args=(short);; esac
 case "$tag" in fp16*) M5_DEPTH=raw16 bash gpu.sh bdc 2 2 4 "${args[@]}";; *) bash gpu.sh bc 2 "$depth" 4 "${args[@]}";; esac
 done
