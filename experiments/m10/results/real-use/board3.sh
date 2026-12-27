#!/bin/bash
# board3.sh "GPU ..." SECONDS OUT : load one GPU at a time (pp512 + tg32 loop), stop everything at the first bad sign.
# bad sign: unreadable power, nvidia-smi slower than 10 s, >= 88 C, or a loaded GPU at < 500 MHz for 5 samples in a row, or a failed run
GPUS=$1; SECS=$2; O=$3; mkdir -p $O; M=$(ls ~/models/bench/*4B*Q8_0*.gguf | head -1); B=~/llama.cpp-m10-ru/build-nccl/bin/llama-bench
echo "model $M" | tee $O/progress.txt
for g in $GPUS; do
  $B --version > /dev/null 2>&1
  ( while :; do CUDA_VISIBLE_DEVICES=$g $B -m $M -ngl 99 -fa 1 -p 512 -n 32 -r 3 -o jsonl 2>> $O/g$g.err >> $O/g$g.jsonl || { echo FAIL >> $O/g$g.err; break; }; done ) & L=$!
  low=0; bad=""; t0=$(date +%s)
  while [ $(($(date +%s) - t0)) -lt $SECS ]; do
    r=$(timeout 10 nvidia-smi -i $g --query-gpu=temperature.gpu,power.draw,clocks.sm,utilization.gpu,clocks_throttle_reasons.active --format=csv,noheader,nounits) || { bad="nvidia-smi slow or failed"; break; }
    echo "$(date +%T), $r" >> $O/g$g.csv
    IFS=', ' read -r t p c u th <<< "$r"
    [[ $p =~ ^[0-9.]+$ ]] || { bad="power unreadable: $r"; break; }
    [ "$t" -ge 88 ] && { bad="hot $t C"; break; }
    if [ "$u" -ge 50 ] && [ "$c" -lt 500 ]; then low=$((low + 1)); else low=0; fi
    [ $low -ge 5 ] && { bad="low clock: $r"; break; }
    kill -0 $L 2>/dev/null || { bad="the load stopped"; break; }
    sleep 2
  done
  kill $L 2>/dev/null; pkill -P $L 2>/dev/null; wait $L 2>/dev/null
  python3 - $g $O <<'P' | tee -a $O/progress.txt
import json,sys
g,o=sys.argv[1:]; v={'pp':[],'tg':[]}
for l in open(f'{o}/g{g}.jsonl'):
    try: d=json.loads(l)
    except ValueError: continue
    v['pp' if d['n_prompt'] else 'tg'].append(d['avg_ts'])
c=[l.split(', ') for l in open(f'{o}/g{g}.csv')]
print(f'GPU {g}:',' '.join(f'{k} n={len(x)} first {x[0]:.1f} last {x[-1]:.1f} min {min(x):.1f}' for k,x in v.items() if x),f'max {max(int(x[1]) for x in c)} C, max {max(float(x[2]) for x in c if x[2][0].isdigit()):.0f} W, {len(c)} samples')
P
  [ -n "$bad" ] && { echo "GPU $g STOP: $bad" | tee -a $O/progress.txt; break; }
done
echo BOARD3_DONE | tee -a $O/progress.txt
