#!/bin/bash
# remaining baseline runs for Qwen4 ; results in ~/q4/rest
W=~/q4/rest; mkdir -p $W; B=~/llama.cpp-m10-ru/build-nccl/bin; M=~/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
while pgrep -f "[b]ench.sh" >/dev/null; do sleep 2; done
export GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1 LLAMA_SPLIT_ATTN_REPLICAS=1 LLAMA_SPLIT_EXPERT_REPLICAS=1 NCCL_PROTO=Simple NCCL_DEBUG=ERROR
G8=0,2,3,4,6,12,13,14
hot() { nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1; }
cool() { while [ $(hot) -gt 50 ]; do sleep 2; done; }
run() { # NAME GPUS cmd...
  n=$1; export CUDA_VISIBLE_DEVICES=$2; shift 2; cool; "$@" > $W/$n.log 2>&1 & p=$!; h=0; w=0
  while kill -0 $p 2>/dev/null; do t=$(hot); [ $t -gt $h ] && h=$t; [ $t -gt 90 ] && { echo "HOT $n $t"; kill $p; exit 4; }
    x=$(nvidia-smi --query-gpu=power.draw --format=csv,noheader,nounits | awk '{s+=$1}END{print int(s)}'); [ $x -gt $w ] && w=$x; sleep 1; done
  wait $p; echo "$n rc=$? max ${h}C gpu_power ${w}W $(date +%T)"; }
be() { grep -oE '"(n_prompt|n_gen|n_depth|avg_ts|stddev_ts)": [0-9.]+' $W/$1.log | sed 's/"//g;s/n_//' | paste -sd' ' | sed 's/prompt:/\n  prompt/g'; echo; }
for p in "$@"; do case $p in
 tg) run tg0 $G8 $B/llama-bench -m $M -ngl 99 -sm tensor -fa 1 -p 512 -n 128 -r 3 -o jsonl; be tg0
     run tg32 $G8 $B/llama-bench -m $M -ngl 99 -sm tensor -fa 1 -p 512 -n 64 -d 32768 -r 2 -o jsonl; be tg32 ;;
 ramp) for s in 8:$G8 10:0,2,3,4,6,8,10,12,13,14 12:0,1,2,3,4,6,8,10,11,12,13,14 14:0,1,2,3,4,5,6,7,8,10,11,12,13,14 15:0,1,2,3,4,5,6,7,8,9,10,11,12,13,14; do
     run ramp${s%%:*} ${s#*:} timeout 300 $B/llama-bench -m $M -ngl 99 -sm tensor -fa 1 -p 512 -n 128 -r 2 -o jsonl; be ramp${s%%:*}; grep -iE "error|abort|assert" $W/ramp${s%%:*}.log | head -3; done ;;
 odd) for r in 1 2; do for s in 14w9:0,1,2,3,4,5,6,7,9,10,11,12,13,14 13no9:0,1,2,3,4,5,6,8,10,11,12,13,14 15:0,1,2,3,4,5,6,7,8,9,10,11,12,13,14; do n=odd_${s%%:*}_$r; run $n ${s#*:} timeout 200 $B/llama-bench -m $M -ngl 99 -sm tensor -fa 1 -p 512 -n 64 -r 2 -o jsonl; be $n; grep -m1 "CUDA error" $W/$n.log; done; done ;;
 kld) T=~/data/wikitext-2-raw/wiki.test.raw; [ -f $T ] || T=$(find ~ -name wiki.test.raw 2>/dev/null | head -1)
     run kldbase $G8 $B/llama-perplexity -m $M -ngl 99 -sm layer -fa 1 -f $T -c 512 --chunks 20 --save-all-logits $W/layer.kld
     run kld $G8 $B/llama-perplexity -m $M -ngl 99 -sm tensor -fa 1 -c 512 --chunks 20 --kl-divergence --kl-divergence-base $W/layer.kld
     grep -E "Final|PPL" $W/kldbase.log | tail -1; grep -E "^Mean|^Maximum|same top" $W/kld.log ;;
 nv) for a in "p1 1 20" "p3 3 20" "p512 512 6" "p1d 1 20 -d 16384" "p512d 512 6 -d 16384"; do echo "== $a"; bash ~/q4/q4nv.sh $a; done ;;
esac; echo "PART_DONE $p"; done
