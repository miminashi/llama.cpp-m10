#!/bin/bash
# mm_nodp4a MAX_N 256 (A, cuBLAS above) vs 1024 (B): 1 GPU pp with several ubatch sizes, then N=8 tensor pp512; builds alternated
set -u
A=~/llama.cpp-m10-rmv/build-nccl/bin
B=~/llama.cpp-m10-mxn/build-nccl/bin
M1=~/models/bench/Qwen3-8B-Q4_K_M.gguf
M8=~/models/bench/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf
D=$(cd "$(dirname "$0")" && pwd); OUT=$D/out; mkdir -p $OUT
export GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1 NCCL_PROTO=LL NCCL_DEBUG=ERROR
cool() { while :; do t=$(nvidia-smi -i $1 --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1); [ $t -le 65 ] && break; sleep 10; done; [ -e $HOME/v2/ABORT ] && exit 3; }
for r in 1 2 3; do
  for b in A B; do
    bin=${!b}
    cool 0
    CUDA_VISIBLE_DEVICES=0 $bin/llama-bench -m $M1 -ngl 99 -fa 1 -p 512 -n 0 -ub 128,256,512 -r 3 -o jsonl > $OUT/g1_${b}_r$r.jsonl 2> $OUT/g1_${b}_r$r.err
    CUDA_VISIBLE_DEVICES=0 $bin/llama-bench -m $M1 -ngl 99 -fa 1 -p 1024 -n 0 -ub 1024 -r 3 -o jsonl >> $OUT/g1_${b}_r$r.jsonl 2>> $OUT/g1_${b}_r$r.err
    cool 0,1,2,3,4,5,6,7
    CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 $bin/llama-bench -m $M8 -sm tensor -ngl 99 -fa 1 -p 512 -n 0 -ub 512 -r 3 -o jsonl > $OUT/g8_${b}_r$r.jsonl 2> $OUT/g8_${b}_r$r.err
    echo "$r $b done" >> $OUT/progress.txt
  done
done
CUDA_VISIBLE_DEVICES=0 $B/test-backend-ops -b CUDA0 -o MUL_MAT > $OUT/tbo_B.txt 2>&1; echo "tbo rc=$?" >> $OUT/progress.txt
echo MXN_DONE >> $OUT/progress.txt
