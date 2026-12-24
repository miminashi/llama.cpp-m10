#!/bin/bash
# nvprof gpu trace of tg on N=8: $1 = build dir (bin), $2 = output name, $3 = model; extra env passed through
export NCCL_PROTO=LL NCCL_DEBUG=ERROR GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1
G=${G:-0,1,2,3,4,5,6,7}
OUT=$HOME/rmv/prof; mkdir -p $OUT
M=${3:-$HOME/models/bench/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf}
maxtemp() { nvidia-smi -i $G --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1; }
[ -e $HOME/v2/ABORT ] && exit 3
until [ "$(maxtemp)" -le 65 ]; do sleep 5; done
CUDA_VISIBLE_DEVICES=$G LD_LIBRARY_PATH=$1 timeout 1500 /usr/local/cuda-12.8/bin/nvprof --print-gpu-trace --csv --normalized-time-unit us --log-file $OUT/$2.csv $1/llama-bench -m $M -sm tensor -p 0 -n 32 -ngl 99 -fa 1 -r 1 > $OUT/$2.out 2> $OUT/$2.err
echo "exit $?"
