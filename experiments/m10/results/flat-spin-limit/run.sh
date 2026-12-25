#!/bin/bash
# flat AllReduce wait limit set to 1 << 10 polls: the run must stop with GGML_ABORT, not hang; then a normal run must work
set -u
S=~/llama.cpp-m10-spin/build-nccl/bin
F=~/llama.cpp-m10-rmv/build-nccl/bin
M=~/models/bench/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf
D=$(cd "$(dirname "$0")" && pwd); OUT=$D/out; mkdir -p $OUT
export GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1 NCCL_PROTO=LL NCCL_DEBUG=ERROR CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
t0=$(date +%s)
timeout 600 $S/llama-bench -m $M -sm tensor -ngl 99 -fa 1 -p 0 -n 32 -r 1 > $OUT/spin.txt 2>&1
echo "spin rc=$? after $(( $(date +%s) - t0 )) s" >> $OUT/result.txt
nvidia-smi --query-gpu=index,memory.used,temperature.gpu --format=csv,noheader >> $OUT/result.txt
pgrep -af "[l]lama-bench" >> $OUT/result.txt
timeout 600 $F/llama-bench -m $M -sm tensor -ngl 99 -fa 1 -p 0 -n 128 -r 2 > $OUT/after.txt 2>&1
echo "after rc=$?" >> $OUT/result.txt
echo SPIN_DONE >> $OUT/result.txt
