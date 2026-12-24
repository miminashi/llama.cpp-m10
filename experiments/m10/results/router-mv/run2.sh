#!/bin/bash
# second A/B with isolation configs: R = router-mv with GGML_CUDA_NO_MMV_F=1 (graph order only, MMVF for the router),
# D = m10-opt with the F16 router model (model change only)
A=$HOME/llama.cpp-m10-lr/build-nccl/bin
B=$HOME/llama.cpp-m10-rmv/build-nccl/bin
M=$HOME/models/bench/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf
F=$HOME/models/requant/35B-A3B-UD-rf16.gguf
S=$(dirname $0)
while [ -e /proc/$1 ]; do sleep 10; done
CFGS="A=$A,$M B=$B,$M C=$B,$F R=$B,$M,GGML_CUDA_NO_MMV_F=1 D=$A,$F" NR=${NR:-4} TAG=${TAG:-iso} $S/abn.sh
