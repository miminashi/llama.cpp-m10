#!/bin/bash
# N=8 x1 vs N=4 x2 (concurrent) tg128/pp512, alternated
export GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1 NCCL_PROTO=LL NCCL_DEBUG=ERROR
B=$HOME/llama.cpp-m10-lcd/build-nccl/bin
M=$HOME/models/bench/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf
cd $HOME/tn4
cool() { while :; do t=$(nvidia-smi -i 0,1,2,3,4,5,6,7 --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1); [ $t -le 65 ] && break; sleep 10; done; [ -e $HOME/v2/ABORT ] && exit 3; }
bench() { CUDA_VISIBLE_DEVICES=$1 $B/llama-bench -m $M -sm tensor -fa 1 -ngl 99 -p 512 -n 128 -r 2 -o csv; }
for r in 1 2; do
  cool; bench 0,1,2,3,4,5,6,7 > n8_r$r.csv 2> n8_r$r.err
  cool; bench 0,1,2,3 > n4a_r$r.csv 2> n4a_r$r.err & bench 4,5,6,7 > n4b_r$r.csv 2> n4b_r$r.err; wait
done
echo TN4_DONE > done.txt
