#!/bin/bash
# kld.sh OUT BUILD_DIR|base [extra args] ; "base" writes the layer-split logits, else the KLD of the tensor split at ctx 512 (40 chunks) and 8192 (2 chunks)
O=$1; b=$2; shift 2; mkdir -p $O; W=~/q4/kldref; mkdir -p $W; G=${G:-0,2,3,4,6,12,13,14}
M=${M:-$HOME/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf}; T=~/data/wikitext-2-raw/wiki.test.raw
export GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1 LLAMA_SPLIT_ATTN_REPLICAS=1 LLAMA_SPLIT_EXPERT_REPLICAS=1 NCCL_PROTO=Simple NCCL_DEBUG=ERROR CUDA_VISIBLE_DEVICES=$G
tmax() { nvidia-smi -i $G --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1; }
for s in "512 40" "8192 2"; do set -- $s "${@:3}"; c=$1; n=$2
  while [ $(tmax) -gt 50 ]; do sleep 2; done
  if [ $b = base ]; then a="-sm layer -f $T --save-all-logits $W/$c.kld"; B=~/llama.cpp-m10-ru; else a="-sm tensor --kl-divergence --kl-divergence-base $W/$c.kld"; B=$b; fi
  $B/build-nccl/bin/llama-perplexity -m $M -ngl 99 -fa 1 $a -c $c --chunks $n $X > $O/kld_$c.log 2>&1 & p=$!
  h=0; while kill -0 $p 2>/dev/null; do t=$(tmax); [ $t -gt $h ] && h=$t; [ $t -gt 90 ] && kill $p; sleep 2; done
  wait $p; echo "ctx $c rc=$? max ${h}C $(grep -E '^Mean|^Maximum|same top|Final' $O/kld_$c.log | tr -s ' ' | paste -sd' ')"
done
