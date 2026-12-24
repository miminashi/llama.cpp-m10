#!/bin/bash
# after $1 exits: ub512 10-chunk PPL of A, B and R (router-mv with GGML_CUDA_NO_MMV_F=1) to see which change moves the ub512 numbers
A=$HOME/llama.cpp-m10-lr/build-nccl/bin
B=$HOME/llama.cpp-m10-rmv/build-nccl/bin
M=$HOME/models/bench/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf
S=$(dirname $0)
while [ -e /proc/$1 ]; do sleep 10; done
mkdir -p $HOME/rmv/kld512c10 && cd $HOME/rmv && OUT=$HOME/rmv/kld512c10 RUNS="A=$A,$M B=$B,$M R=$B,$M,GGML_CUDA_NO_MMV_F=1" CH=10 $S/kld.sh
