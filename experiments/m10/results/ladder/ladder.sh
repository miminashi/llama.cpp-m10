#!/bin/bash
# contribution ladder on one commit and one GPU set, steps alternated in rounds; also the baseline build
set -u
F=${F:-$HOME/llama.cpp-m10-rmv/build-nccl/bin}
O=${O:-$HOME/llama.cpp-m10-base0/build-nccl/bin}
M=${M:-$HOME/models/bench/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf}
MR=${MR:-$HOME/models/requant/35B-A3B-UD-rf16.gguf}
MV=${MV:-$HOME/models/requant/35B-A3B-v5o.gguf}
G4=0,1,2,3
G8=0,1,2,3,4,5,6,7
ROUNDS=${ROUNDS:-3}
D=$(cd "$(dirname "$0")" && pwd); OUT=${OUT:-$D/out}; mkdir -p $OUT
export NCCL_PROTO=LL NCCL_DEBUG=ERROR
cool() { while :; do t=$(nvidia-smi -i $G8 --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1); [ $t -le 65 ] && break; sleep 10; done; [ -e $HOME/v2/ABORT ] && exit 3; }
# name | bin | gpus | allreduce | split experts | model | extra args
STEPS=(
  "base0_layer4|$O|$G4|nccl|0|$M|-sm layer"
  "layer4|$F|$G4|nccl|0|$M|-sm layer"
  "tensor4_nccl|$F|$G4|nccl|0|$M|-sm tensor"
  "tensor4_flat|$F|$G4|flat|0|$M|-sm tensor"
  "tensor4_flat_split|$F|$G4|flat|1|$M|-sm tensor"
  "tensor8_flat_split|$F|$G8|flat|1|$M|-sm tensor"
  "tensor8_rf16|$F|$G8|flat|1|$MR|-sm tensor"
  "tensor8_v5o|$F|$G8|flat|1|$MV|-sm tensor"
  "base0_tensor8|$O|$G8|flat|1|$M|-sm tensor"
)
for r in $(seq 1 $ROUNDS); do
  for s in "${STEPS[@]}"; do
    IFS='|' read -r name bin gpus ar sp model extra <<< "$s"
    cool
    GGML_CUDA_ALLREDUCE=$ar LLAMA_SPLIT_EXPERTS=$sp CUDA_VISIBLE_DEVICES=$gpus $bin/llama-bench -m $model $extra -fa 1 -ngl 99 -p 512 -n 128 -r 2 -o jsonl > $OUT/${name}_r$r.jsonl 2> $OUT/${name}_r$r.err
    echo "$r $name rc=$? $(nvidia-smi -i $G8 --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1)C" >> $OUT/progress.txt
  done
done
echo LADDER_DONE >> $OUT/progress.txt
