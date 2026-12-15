#!/bin/bash
set -euo pipefail
cd /home/xavier/Futureform/llm
exec 9>/run/lock/futureform-clocks
flock -n 9
g=/sys/class/devfreq/17000000.gv11b
e=/sys/kernel/debug/bpmp/debug/clk/emc
[[ $(cat "$e/mrq_rate_locked") == 0 && $(cat "$g/max_freq") == 1377000000 ]] || exit 2
d=$(mktemp -d /run/ff-freq.XXXXXX)
jetson_clocks --store "$d/state"
restore(){
 set +e
 echo 2133000000 > "$e/rate"
 echo 1377000000 > "$g/max_freq"
 jetson_clocks --restore "$d/state" && rm "$d/state" && rmdir "$d"
 jetson_clocks --show | grep -E '^GPU |^EMC |^cpu0:'
}
trap restore EXIT
trap 'exit 130' INT TERM HUP
jetson_clocks
for pair in '1377000000 2133000000' '1032750000 2133000000' '675750000 2133000000' '1377000000 1600000000' '1377000000 1866000000' '1377000000 2133000000'; do
 read -r gpu emc <<< "$pair"
 if [[ ${1:-} == finish && $emc != 1866000000 && ${last:-} != 1866000000 ]]; then continue; fi; last=$emc
 echo 1377000000 > "$g/max_freq"
 echo "$gpu" > "$g/min_freq"
 echo "$gpu" > "$g/max_freq"
 echo "$emc" > "$e/rate"
 echo "GPU $(cat "$g/cur_freq") EMC $(cat "$e/rate")"
 [[ $(cat "$e/rate") == "$emc" && $(cat "$g/cur_freq") == "$gpu" ]]
 runuser -u xavier -- bash -c 'set -e; f=results/freq/$1-$2-$(date +%s).json; ~/runtimes/llama.cpp-b8500/build/bin/llama-bench -m ../models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf -ngl 99 -fa 1 -t 2 -p 128,512 -n 64 -r 3 -o json > "$f" 2>"$f.log"; grep avg_ts "$f"' ff "$gpu" "$emc"
done
