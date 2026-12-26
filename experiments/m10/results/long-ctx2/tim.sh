#!/bin/bash
export LLAMA_SPLIT_ATTN_REPLICAS=1 GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1 NCCL_PROTO=LL NCCL_DEBUG=ERROR CUDA_VISIBLE_DEVICES=0,2,3,4,6,12,13,14
B=~/llama.cpp-m10-lcd/build-nccl/bin/llama-bench
for v in 1 0; do while [ "$(nvidia-smi -i $CUDA_VISIBLE_DEVICES --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1)" -gt 48 ]; do sleep 3; done; [ -e ~/v2/ABORT ] && exit 3; e=; [ $v = 1 ] && e=META_ASYNC=1
env $e $B -m ~/models/bench/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf -sm tensor -fa 1 -ngl 99 -p 512 -n 0 -d 32768 -r 2 -o jsonl > ~/lc2/tim_$v.jsonl 2> ~/lc2/tim_$v.err; done
