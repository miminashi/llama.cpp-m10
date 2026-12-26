#!/bin/bash
export LLAMA_SPLIT_ATTN_REPLICAS=1 RR=1 DEPTHS="0 32768 65536"
exec bash ~/lc/ab.sh ~/lc2/ab1 1 base=$HOME/llama.cpp-m10-lc/build-nccl new=$HOME/llama.cpp-m10-lcd/build-nccl
