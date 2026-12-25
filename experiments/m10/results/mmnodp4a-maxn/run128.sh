#!/bin/bash
# MAX_N 256 (A) vs 128 (C): 1 GPU pp512 with ubatch 128 / 192 / 256, builds alternated
set -u
A=~/llama.cpp-m10-rmv/build-nccl/bin
C=~/llama.cpp-m10-mxn/build-nccl/bin
M1=~/models/bench/Qwen3-8B-Q4_K_M.gguf
D=$(cd "$(dirname "$0")" && pwd); OUT=$D/out128; mkdir -p $OUT
cool() { while :; do t=$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader); [ $t -le 65 ] && break; sleep 10; done; }
for r in 1 2 3; do
  for b in A C; do
    bin=${!b}; cool
    CUDA_VISIBLE_DEVICES=0 $bin/llama-bench -m $M1 -ngl 99 -fa 1 -p 512 -n 0 -ub 128,192,256 -r 3 -o jsonl > $OUT/g1_${b}_r$r.jsonl 2> $OUT/g1_${b}_r$r.err
  done
done
echo DONE >> $OUT/progress.txt
