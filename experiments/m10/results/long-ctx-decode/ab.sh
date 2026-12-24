#!/bin/bash
# usage: ab.sh <depth> <order e.g. "A B A B"> [n]   A = baseline mvgn, B = lcd
D=$1; ORDER=$2; N=${3:-128}
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1 NCCL_PROTO=LL NCCL_DEBUG=ERROR
for x in $ORDER; do
  [ -e ~/v2/ABORT ] && { echo ABORTED; exit 1; }
  if [ $x = A ]; then B=~/llama.cpp-m10-mvgn/build-nccl/bin; else B=~/llama.cpp-m10-lcd/build-nccl/bin; fi
  ~/lcd/cool.sh 0,1,2,3,4,5,6,7
  t0=$(nvidia-smi -i 0,1,2,3,4,5,6,7 --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1)
  $B/llama-bench -m ~/models/bench/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf -sm tensor -fa 1 -ngl 99 -p 0 -n $N -d $D -r 1 -o csv > /tmp/ab_$$.csv 2>/dev/null &
  P=$!; bash ~/v2/wdpid.sh $P 0,1,2,3,4,5,6,7 & W=$!
  wait $P; kill $W 2>/dev/null
  t1=$(nvidia-smi -i 0,1,2,3,4,5,6,7 --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1)
  ts=$(tail -1 /tmp/ab_$$.csv | awk -F, "{print \$(NF-1)}")
  echo "$(date +%T) d=$D $x tg$N=$ts start=${t0}C end=${t1}C"
done
