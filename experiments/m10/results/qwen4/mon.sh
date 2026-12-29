#!/bin/bash
# mon.sh OUT ; every second: clock of the CPU that runs the busiest llama-server thread, and the busiest other processes since the last sample
declare -A last
while sleep 1; do
  p=$(pgrep -x llama-server | tail -1); [ -n "$p" ] || continue
  read lwp cpu < <(for t in /proc/$p/task/*; do awk '{print $14+$15,$1,$39}' $t/stat 2>/dev/null; done | sort -rn | head -1 | cut -d' ' -f2,3)
  o=; for s in /proc/[0-9]*/stat; do l=$(<$s) 2>/dev/null || continue; id=${l%% *}; n=${l#*(}; n=${n%%)*}; r=(${l##*) }); u=$((r[11]+r[12])); d=$((u-${last[$id]:-$u})); last[$id]=$u; [ $d -ge 8 ] && [ $id != $p ] && o="$o $n:$d"; done 2>/dev/null
  echo "$(date +%T) cpu$cpu $(($(cat /sys/devices/system/cpu/cpu$cpu/cpufreq/scaling_cur_freq)/1000)) others$o"
done > $1
