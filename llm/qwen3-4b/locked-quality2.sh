#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
# Run as xavier. Only the clock settings require privileges.
sudo -S -p "" -v
sudo -n bash -c '
set -eu
exec 9>/run/lock/futureform-clocks
flock -n 9 || exit 2
d=$(mktemp -d /run/ff-clocks.XXXXXX)
jetson_clocks --store "$d/state"
restore() {
    jetson_clocks --restore "$d/state" && rm "$d/state" && rmdir "$d"
    jetson_clocks --show | grep -E "^GPU |^cpu0:|^EMC "
}
trap restore EXIT
trap "exit 130" INT TERM HUP
jetson_clocks
jetson_clocks --show | grep -E "^GPU |^cpu0:|^EMC "
runuser -u xavier -- bash ./quality2.sh Qwen3-4B-Instruct-2507-Q4_K_M.gguf clauses -t 8 -fa on "$@"
' ff "$@"
