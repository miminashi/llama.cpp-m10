#!/bin/bash
# wikitext-2 PPL/KLD vs the -sm layer N=8 logits (~/sn/layer.kld), c=512, 40 chunks, 8 GPUs tensor. RUNS = "name=bindir,model[,VAR=val...] ..."
export NCCL_PROTO=LL NCCL_DEBUG=ERROR GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1
CH=${CH:-40}
OUT=$HOME/rmv/kld; mkdir -p $OUT
maxtemp() { nvidia-smi -i 0,1,2,3,4,5,6,7 --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1; }
for c in $RUNS; do
  name=${c%%=*}; rest=${c#*=}; IFS=, read -ra parts <<< "$rest"; bin=${parts[0]}; M=${parts[1]}
  [ -s $OUT/$name.log ] && grep -q "Mean *KLD" $OUT/$name.log && continue
  [ -e $HOME/v2/ABORT ] && { echo ABORTED >> $OUT/progress.txt; exit 3; }
  until [ "$(maxtemp)" -le 65 ]; do sleep 5; done
  echo "$(date +%T) $name" >> $OUT/progress.txt
  env "${parts[@]:2}" CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 LD_LIBRARY_PATH=$bin timeout 3000 $bin/llama-perplexity -m $M -f $HOME/data/wikitext-2-raw/wiki.test.raw -c 512 --chunks $CH -sm tensor -fa 1 -ngl 99 --kl-divergence-base $HOME/sn/layer.kld --kl-divergence > $OUT/$name.log 2>&1
  echo "  exit $? $(grep -o 'Mean *KLD.*' $OUT/$name.log)" >> $OUT/progress.txt
done
echo KLD_DONE >> $OUT/progress.txt
