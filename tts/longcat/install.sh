#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.tools"
source_dir=${1:-/dev/shm/lc2/build/bin}
target=${2:-longcat}
[[ $target == longcat || $target == longcat-q8y64 || $target == longcat-vae ]] || exit 2
stage=$(mktemp -d .longcat-XXXXXX)
trap 'rm -rf -- "$stage"' EXIT
install -m755 "$source_dir/audiocpp_cli" "$stage/"
for lib in "$source_dir"/*.so*; do
    if [[ -e $lib ]]; then cp -a "$lib" "$stage/"; fi
done
(
    cd "$stage"
    export LD_LIBRARY_PATH="$PWD${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    deps=$(ldd ./audiocpp_cli)
    if grep -Eq '/dev/shm/|not found' <<< "$deps"; then echo "$deps"; exit 1; fi
    ./audiocpp_cli --list-devices | grep 'CUDA:0'
    shopt -s nullglob
    sha256sum audiocpp_cli *.so* > runtime.sha256

)
if [[ -e $target ]]; then echo 'Move existing runtime aside before reinstalling.' >&2; exit 1; fi
mv -T "$stage" "$target"
sync -f "$target"
