#!/bin/bash
# noise floor of the KLD: layer split with another ubatch, unmodified kernels, tensor split without the expert options
while pgrep -f "[q]4rest.sh odd|[q]4odd.sh" >/dev/null; do sleep 2; done
eval "$(sed -n '3,14p' ~/q4/q4rest.sh | grep -v pgrep)"
K="-m $M -fa 1 -ngl 99 -c 512 --chunks 20 --kl-divergence --kl-divergence-base $W/layer.kld"
sum() { echo "$1 $(grep -E '^Mean +KLD|^Maximum KLD|same top' $W/$1.log | tr -s ' \n' ' ')"; }
run k_layer_ub128 $G8 $B/llama-perplexity $K -sm layer -ub 128; sum k_layer_ub128
run k_base0_layer $G8 ~/llama.cpp-m10-base0/build-nccl/bin/llama-perplexity $K -sm layer; sum k_base0_layer
export LLAMA_SPLIT_EXPERTS=0 LLAMA_SPLIT_EXPERT_REPLICAS=0; run k_tensor_noexp $G8 $B/llama-perplexity $K -sm tensor; sum k_tensor_noexp
