#!/bin/bash
set -eu
cd /dev/shm/lc2
for f in CMakeLists.txt src/framework/debug/trace.cpp app/cli/main.cpp "$@"; do
    tar xOf ../longcat-src.tgz audio.cpp-7c0253d24a754f77484c2930a1b84e2e1435d3e8/"$f" | diff --label a/"$f" --label b/"$f" -U0 - "$f" || test $? = 1
done
