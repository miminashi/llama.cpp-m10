#!/bin/bash
export LLAMA_SPLIT_ATTN_REPLICAS=1
N=$HOME/llama.cpp-m10-lcd/build-nccl
T0=50 bash ~/lc/kld.sh $N ~/lc2/kld1 "short deep few"
RR=2 DEPTHS="0 32768 65536" bash ~/lc/ab.sh ~/lc2/ab2 3 base=$HOME/llama.cpp-m10-lc/build-nccl new=$N
