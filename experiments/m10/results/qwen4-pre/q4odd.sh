#!/bin/bash
# is the 15 GPU crash from GPU 9 or from the odd count? each case twice, short runs
while pgrep -f "[q]4rest.sh kld" >/dev/null; do sleep 2; done
sed -i 's/^ kld) / odd) for r in 1 2; do for s in 14w9:0,1,2,3,4,5,6,7,9,10,11,12,13,14 13no9:0,1,2,3,4,5,6,8,10,11,12,13,14 15:0,1,2,3,4,5,6,7,8,9,10,11,12,13,14; do n=odd_${s%%:*}_$r; run $n ${s#*:} timeout 200 $B\/llama-bench -m $M -ngl 99 -sm tensor -fa 1 -p 512 -n 64 -r 2 -o jsonl; be $n; grep -m1 "CUDA error" $W\/$n.log; done; done ;;\n&/' ~/q4/q4rest.sh
bash ~/q4/q4rest.sh odd > ~/q4/rest3.out 2>&1
