#!/bin/bash
# tg A/B: m10-opt build vs kquant-mmvq build, on base and the dense type variants. $1 = PID to wait for
export NCCL_PROTO=LL NCCL_DEBUG=ERROR GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1
while [ -n "$1" ] && kill -0 $1 2>/dev/null; do sleep 10; done
declare -A B
B[old]=$HOME/llama.cpp-m10/build-nccl/bin
B[kq]=$HOME/llama.cpp-m10-kq/build-nccl/bin
OUT=$HOME/v2/ab3; mkdir -p $OUT
declare -A M
M[base]=$HOME/models/bench/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf
for v in v2o v5o v6o; do M[$v]=$HOME/models/requant/35B-A3B-$v.gguf; done
declare -A G
G[t4]=2,3,6,7
G[t8]=0,1,2,3,4,5,6,7
maxtemp() { nvidia-smi -i ${G[$1]} --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1; }
for r in 1 2; do
  if [ $r -eq 1 ]; then bo="old kq"; else bo="kq old"; fi
  for c in t4 t8; do
    for v in base v2o v5o v6o; do
      for b in $bo; do
        f=$OUT/${c}_${v}_${b}_r$r
        [ -s $f.jsonl ] && continue
        [ -e $HOME/v2/ABORT ] && exit 3
        until [ "$(maxtemp $c)" -le 65 ]; do sleep 5; done
        echo "$(date +%T) r$r $c $v $b" >> $OUT/progress.txt
        CUDA_VISIBLE_DEVICES=${G[$c]} timeout 1500 ${B[$b]}/llama-bench -m ${M[$v]} -sm tensor -p 0 -n 128 -ngl 99 -fa 1 -r 3 -o jsonl > $f.jsonl 2> $f.err
        echo "  exit $?" >> $OUT/progress.txt
      done
    done
  done
done
echo AB_DONE >> $OUT/progress.txt
