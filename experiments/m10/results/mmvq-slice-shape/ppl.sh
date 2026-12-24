#!/bin/bash
# wikitext-2 PPL, c=512, 10 chunks, 8 GPUs: A = m10-opt build (lcd), B = mvq8 build (mss)
# UB=1: one token per ubatch, so the mat-vec (decode) kernels are used, not MMQ
UB=${UB:-512}
export NCCL_PROTO=LL NCCL_DEBUG=ERROR GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1
OUT=$HOME/mss/ppl_ub$UB; mkdir -p $OUT
M=$HOME/models/bench/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf
maxtemp() { nvidia-smi -i 0,1,2,3,4,5,6,7 --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1; }
for b in A B; do
  [ -e $HOME/v2/ABORT ] && { echo ABORTED >> $OUT/progress.txt; exit 3; }
  d=lcd; [ $b = B ] && d=mss
  until [ "$(maxtemp)" -le 65 ]; do sleep 5; done
  echo "$(date +%T) $b" >> $OUT/progress.txt
  CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 timeout 1800 $HOME/llama.cpp-m10-$d/build-nccl/bin/llama-perplexity -m $M -f $HOME/data/wikitext-2-raw/wiki.test.raw -c 512 --chunks 10 -b 512 -ub $UB -sm tensor -fa 1 -ngl 99 > $OUT/$b.log 2>&1
  echo "  exit $? $(grep -o 'Final estimate.*' $OUT/$b.log)" >> $OUT/progress.txt
done
echo PPL_DONE >> $OUT/progress.txt
