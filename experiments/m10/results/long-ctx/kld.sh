#!/bin/bash
# usage: kld.sh BUILD OUT TESTS ; KLD of tensor split N=8 against layer split.
# short: -c 512, 40 chunks (reference ~/sn/layer.kld). deep: -c 8192, 2 chunks. few: -c 6144, but 4 tokens per ubatch (decode path)
set -u
B=$1/bin; OUT=$2; T=$3; mkdir -p $OUT
G=${G:-0,2,3,4,6,12,13,14}; F=${REF:-$HOME/llama.cpp-m10-rmv/build-nccl}/bin
export NCCL_PROTO=LL NCCL_DEBUG=ERROR GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1 CUDA_VISIBLE_DEVICES=$G
M=$HOME/models/bench/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf; W=$HOME/data/wikitext-2-raw/wiki.test.raw; 
run() { while [ "$(nvidia-smi -i $G --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1)" -gt ${T0:-50} ]; do sleep 3; done
  [ -e ~/v2/ABORT ] && exit 3; "$@"; }
for t in $T; do case $t in
  short) run $B/llama-perplexity -ngl 99 -fa 1 -c 512 --chunks 40 -m $M -sm tensor --kl-divergence-base ~/sn/layer.kld --kl-divergence ;;
  deep|few) C=8192; [ $t = few ] && C=6144; D=$HOME/lc/layer$C.kld; [ -s $D ] || run env -u LLAMA_SPLIT_ATTN_REPLICAS $F/llama-perplexity -ngl 99 -fa 1 -c $C --chunks 2 -m $M -sm layer -f $W --kl-divergence-base $D > $OUT/ref.log 2>&1
    ub=512; [ $t = few ] && ub=4
    run $B/llama-perplexity -ngl 99 -fa 1 -c $C --chunks 2 -b 512 -ub $ub -m $M -sm tensor --kl-divergence-base $D --kl-divergence ;;
esac > $OUT/$t.log 2>&1; echo "$t rc=$? $(grep -E "^Mean +KLD|^Mean +PPL|^Maximum KLD|same top" $OUT/$t.log | tr -s ' \n' ' ')" >> $OUT/kld.txt; done
echo KLD_DONE >> $OUT/kld.txt
