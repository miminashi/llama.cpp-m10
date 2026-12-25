#!/bin/bash
# usage: ab.sh OUT ROUNDS NAME=BUILD_DIR[,ENV=V...] ... ; alternate builds, pp512/tg128 at depth 0 and 32k, N=8 tensor
set -u
OUT=$1; R=$2; shift 2; mkdir -p $OUT
G=${G:-0,2,3,4,6,12,13,14}; DEPTHS=${DEPTHS:-0 32768}; RR=${RR:-2}
export GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1 NCCL_PROTO=LL NCCL_DEBUG=ERROR CUDA_VISIBLE_DEVICES=$G
tmax() { nvidia-smi -i $G --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1; }
for r in $(seq $R); do for d in $DEPTHS; do for s in "$@"; do
  [ -e ~/v2/ABORT ] && { echo ABORT >> $OUT/progress.txt; exit 3; }
  n=${s%%=*}; v=${s#*=}; b=${v%%,*}; e=; [ "$v" != "$b" ] && e=$(echo ${v#*,} | tr , ' ')
  while [ "$(tmax)" -gt ${T0:-50} ]; do sleep 3; done
  env $e $b/bin/llama-bench -m ~/models/bench/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf -sm tensor -fa 1 -ngl 99 -p 512 -n 128 -d $d -r $RR -o jsonl > $OUT/${n}_d${d}_r$r.jsonl 2> $OUT/${n}_d${d}_r$r.err
  echo "$n d=$d r=$r rc=$? $(tmax)C $(grep -o "\"avg_ts\": *[0-9.]*" $OUT/${n}_d${d}_r$r.jsonl | grep -o "[0-9.]*$" | tr "\n" " ")" >> $OUT/progress.txt
done; done; done
echo DONE >> $OUT/progress.txt
