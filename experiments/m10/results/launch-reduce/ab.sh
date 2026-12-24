#!/bin/bash
# pp512/tg128 A/B/C on N=8: A = m10-opt build (shx), B = 49 only (bin49), C = 49 + 68 (lr). Rotates the order each round.
# G = GPU list (default 0-7), NR = rounds, TAG = output subdir
export NCCL_PROTO=LL NCCL_DEBUG=ERROR GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1
declare -A B
B[A]=$HOME/llama.cpp-m10-shx/build-nccl/bin
B[B]=$HOME/lr/bin49
B[C]=$HOME/llama.cpp-m10-lr/build-nccl/bin
G=${G:-0,1,2,3,4,5,6,7}
NR=${NR:-4}
OUT=$HOME/lr/ab_${TAG:-n8}; mkdir -p $OUT
M=$HOME/models/bench/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf
maxtemp() { nvidia-smi -i $G --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1; }
for r in $(seq 1 $NR); do
  case $((r % 3)) in 1) bo="A B C";; 2) bo="C A B";; 0) bo="B C A";; esac
  for b in $bo; do
    f=$OUT/${b}_r$r
    [ -s $f.jsonl ] && continue
    [ -e $HOME/v2/ABORT ] && { echo ABORTED >> $OUT/progress.txt; exit 3; }
    until [ "$(maxtemp)" -le 65 ]; do sleep 5; done
    echo "$(date +%T) r$r $b $(maxtemp)C" >> $OUT/progress.txt
    CUDA_VISIBLE_DEVICES=$G LD_LIBRARY_PATH=${B[$b]} timeout 1500 ${B[$b]}/llama-bench -m $M -sm tensor -p 512 -n 128 -ngl 99 -fa 1 -r 3 -o jsonl > $f.jsonl 2> $f.err
    echo "  exit $? max $(maxtemp)C" >> $OUT/progress.txt
  done
done
echo AB_DONE >> $OUT/progress.txt
