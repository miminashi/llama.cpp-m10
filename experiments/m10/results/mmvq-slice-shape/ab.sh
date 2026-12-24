#!/bin/bash
# tg A/B on 8 GPUs: A = m10-opt build (lcd), B = mvq8 build (mss). Alternates order each round.
export NCCL_PROTO=LL NCCL_DEBUG=ERROR GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1
declare -A B
B[A]=$HOME/llama.cpp-m10-lcd/build-nccl/bin
B[B]=$HOME/llama.cpp-m10-mss/build-nccl/bin
OUT=$HOME/mss/ab; mkdir -p $OUT
M=$HOME/models/bench/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf
G=0,1,2,3,4,5,6,7
NR=${NR:-4}
maxtemp() { nvidia-smi -i $G --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1; }
for r in $(seq 1 $NR); do
  if [ $((r % 2)) -eq 1 ]; then bo="A B"; else bo="B A"; fi
  for b in $bo; do
    f=$OUT/${b}_r$r
    [ -s $f.jsonl ] && continue
    [ -e $HOME/v2/ABORT ] && { echo ABORTED >> $OUT/progress.txt; exit 3; }
    until [ "$(maxtemp)" -le 65 ]; do sleep 5; done
    echo "$(date +%T) r$r $b" >> $OUT/progress.txt
    CUDA_VISIBLE_DEVICES=$G timeout 1500 ${B[$b]}/llama-bench -m $M -sm tensor -p 0 -n 128 -ngl 99 -fa 1 -r 3 -o jsonl > $f.jsonl 2> $f.err
    echo "  exit $?" >> $OUT/progress.txt
  done
done
echo AB_DONE >> $OUT/progress.txt
