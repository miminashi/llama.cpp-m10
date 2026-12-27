#!/bin/bash
# board3x4.sh SECONDS OUT ["GPU ..."] : load the GPUs of board 3 at the same time (one llama-bench loop each), stop all at the first bad sign (as board3.sh)
SECS=$1; O=$2; GPUS=${3:-8 9 10 11}; mkdir -p $O; M=~/models/bench/Qwen3-4B-Q8_0.gguf; B=~/llama.cpp-m10-ru/build-nccl/bin/llama-bench
declare -A L low; bad=""
for g in $GPUS; do
  ( trap 'kill $C 2>/dev/null; exit' TERM; while :; do CUDA_VISIBLE_DEVICES=$g $B -m $M -ngl 99 -fa 1 -p 512 -n 32 -r 3 -o jsonl 2>> $O/g$g.err >> $O/g$g.jsonl & C=$!; wait $C || { echo FAIL >> $O/g$g.err; break; }; done ) & L[$g]=$!; low[$g]=0
done
t0=$(date +%s)
while [ -z "$bad" ] && [ $(($(date +%s) - t0)) -lt $SECS ]; do
  r=$(timeout 10 nvidia-smi -i ${GPUS// /,} --query-gpu=index,temperature.gpu,power.draw,clocks.sm,utilization.gpu,clocks_throttle_reasons.active --format=csv,noheader,nounits) || { bad="nvidia-smi slow or failed"; break; }
  while IFS=', ' read -r g t p c u th; do
    echo "$(date +%T), $t, $p, $c, $u, $th" >> $O/g$g.csv
    [[ $p =~ ^[0-9.]+$ ]] || { bad="GPU $g power unreadable: $p"; break; }
    [ "$t" -ge 88 ] && { bad="GPU $g hot $t C"; break; }
    if [ "$u" -ge 50 ] && [ "$c" -lt 500 ]; then low[$g]=$((low[$g] + 1)); else low[$g]=0; fi
    [ ${low[$g]} -ge 5 ] && { bad="GPU $g low clock $c MHz $p W"; break; }
    kill -0 ${L[$g]} 2>/dev/null || { bad="GPU $g the load stopped"; break; }
  done <<< "$r"
  sleep 2
done
echo "ran $(($(date +%s) - t0)) s, stop reason: ${bad:-time is up}" | tee -a $O/progress.txt
kill ${L[@]} 2>/dev/null; wait 2>/dev/null
echo BOARD3X4_DONE | tee -a $O/progress.txt
