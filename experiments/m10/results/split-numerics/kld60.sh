#!/bin/bash
# KLD of tensor split N=8 against layer split N=8 logits (base model), 40 chunks
export NCCL_PROTO=LL NCCL_DEBUG=ERROR GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1
G=0,1,2,3,4,5,6,7
M=$HOME/models/bench/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf
W=$HOME/data/wikitext-2-raw/wiki.test.raw
cd $HOME/sn
maxtemp() { nvidia-smi -i $G --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1; }
run() { until [ "$(maxtemp)" -le 65 ]; do sleep 5; done; [ -e $HOME/v2/ABORT ] && exit 3
  B=$1; shift; CUDA_VISIBLE_DEVICES=$G timeout 3000 $B/llama-perplexity -ngl 99 -fa 1 -c 512 --chunks 40 -m $M "$@"; }
F=$HOME/llama.cpp-m10-lcd/build-nccl/bin
O=$HOME/llama.cpp-m10-base0/build-nccl/bin
[ -s layer.kld ] || run $F -sm layer -f $W --kl-divergence-base layer.kld > layer_base.log 2>&1
run $F -sm tensor --kl-divergence-base layer.kld --kl-divergence > kld_tensor_final.log 2>&1; echo "tensor_final $?" >> done.txt
run $O -sm layer --kl-divergence-base layer.kld --kl-divergence > kld_layer_base0.log 2>&1; echo "layer_base0 $?" >> done.txt
run $O -sm tensor --kl-divergence-base layer.kld --kl-divergence > kld_tensor_base0.log 2>&1; echo "tensor_base0 $?" >> done.txt
echo KLD60_DONE >> done.txt
