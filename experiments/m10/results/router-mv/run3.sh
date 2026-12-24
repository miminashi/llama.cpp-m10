#!/bin/bash
# after $1 exits: decode-path KLD (-ub 1, 10 chunks) for A / B / C, then the MTP draft check
A=$HOME/llama.cpp-m10-lr/build-nccl/bin
B=$HOME/llama.cpp-m10-rmv/build-nccl/bin
M=$HOME/models/bench/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf
F=$HOME/models/requant/35B-A3B-UD-rf16.gguf
S=$(dirname $0)
while [ -e /proc/$1 ]; do sleep 10; done
RUNS="A=$A,$M B=$B,$M C=$B,$F" UB=1 CH=10 $S/kld.sh || exit $?
$S/mtp.sh
