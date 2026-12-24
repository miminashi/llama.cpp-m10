#!/bin/bash
# wikitext-2 PPL/KLD vs the -sm layer N=8 logits (~/sn/layer.kld), c=512, CH chunks, 8 GPUs tensor; UB=1 is the decode path
UB=${UB:-512}
CH=${CH:-10}
export NCCL_PROTO=LL NCCL_DEBUG=ERROR GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1
OUT=$HOME/lr/ppl_${TAG:+${TAG}_}ub${UB}_c$CH; mkdir -p $OUT
M=$HOME/models/bench/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf
maxtemp() { nvidia-smi -i 0,1,2,3,4,5,6,7 --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1; }
for b in A B; do
  [ -s $OUT/$b.log ] && grep -q "Mean *KLD" $OUT/$b.log && continue
  [ -e $HOME/v2/ABORT ] && { echo ABORTED >> $OUT/progress.txt; exit 3; }
  d=shx; [ $b = B ] && d=lr
  until [ "$(maxtemp)" -le 65 ]; do sleep 5; done
  echo "$(date +%T) $b" >> $OUT/progress.txt
  CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 timeout 3000 $HOME/llama.cpp-m10-$d/build-nccl/bin/llama-perplexity -m $M -f $HOME/data/wikitext-2-raw/wiki.test.raw -c 512 --chunks $CH -b 512 -ub $UB -sm tensor -fa 1 -ngl 99 --kl-divergence-base $HOME/sn/layer.kld --kl-divergence > $OUT/$b.log 2>&1
  echo "  exit $? $(grep -o 'Mean *KLD.*' $OUT/$b.log)" >> $OUT/progress.txt
done
echo PPL_DONE >> $OUT/progress.txt
