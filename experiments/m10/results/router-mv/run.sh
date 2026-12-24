#!/bin/bash
# A/B (A = m10-opt + base model, B = router-mv + base model, C = router-mv + F16 router model), then PPL/KLD of the same three
A=$HOME/llama.cpp-m10-lr/build-nccl/bin
B=$HOME/llama.cpp-m10-rmv/build-nccl/bin
M=$HOME/models/bench/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf
F=$HOME/models/requant/35B-A3B-UD-rf16.gguf
S=$(dirname $0)
CFGS="A=$A,$M B=$B,$M C=$B,$F" NR=${NR:-4} TAG=${TAG:-final} $S/abn.sh || exit $?
RUNS="A=$A,$M B=$B,$M C=$B,$F" $S/kld.sh
