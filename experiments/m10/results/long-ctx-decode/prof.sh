#!/bin/bash
# usage: prof.sh <bin dir> <depth> <tag> [extra args]
B=$1; D=$2; T=$3; shift 3
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1 NCCL_PROTO=LL NCCL_DEBUG=ERROR
cd ~/lcd
/usr/local/bin/nsys profile -t cuda --cuda-graph-trace=node -o ~/lcd/$T -f true \
  $B/llama-bench -m ~/models/bench/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf -sm tensor -fa 1 -ngl 99 -p 0 -n 32 -d $D -r 1 "$@" > ~/lcd/$T.out 2>&1
echo EXIT $? >> ~/lcd/$T.out
