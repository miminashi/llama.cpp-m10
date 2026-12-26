#!/bin/bash
# prof.sh BUILD OUT DEPTH : gpu trace of pp512 for all 8 GPUs
mkdir -p $2; G=0,2,3,4,6,12,13,14
while [ $(nvidia-smi -i $G --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1) -gt 50 ]; do sleep 3; done
export GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1 LLAMA_SPLIT_ATTN_REPLICAS=1 NCCL_PROTO=LL NCCL_DEBUG=ERROR CUDA_VISIBLE_DEVICES=$G
M=~/models/bench/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf
NV=$(ls /usr/local/cuda*/bin/nvprof | head -1)
$NV --print-gpu-trace --csv --normalized-time-unit us --log-file $2/trace.csv $1/bin/llama-bench -m $M -sm tensor -fa 1 -ngl 99 -p 512 -n 0 -d $3 -r 2 -o md > $2/bench.txt 2>&1
echo rc=$?; cat $2/bench.txt | tail -5; ls -la $2
