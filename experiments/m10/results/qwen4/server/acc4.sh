#!/bin/bash
# acc4.sh OUT DEPTH ; MTP acceptance of the baseline and the new build for Qwen4, 48 continuations at one depth
O=$1; D=$2; mkdir -p $O; O=$(cd $O && pwd); cd ~/ru; G=0,2,3,4,6,12,13,14
export GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1 LLAMA_SPLIT_ATTN_REPLICAS=1 LLAMA_SPLIT_EXPERT_REPLICAS=1 NCCL_PROTO=Simple NCCL_DEBUG=ERROR CUDA_VISIBLE_DEVICES=$G
T() { nvidia-smi -i $G --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1; }
for n in base new; do b=~/llama.cpp-m10-ru/build-nccl; a="-ub 512"; [ $n = new ] && { b=~/llama.cpp-m10-q4/build-nccl; a="-ub 1024"; }
  while [ $(T) -gt 50 ]; do sleep 2; done
  $b/bin/llama-server -m ~/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf -ngl 99 -sm tensor -fa on -c 131072 -np 1 --port 8099 --spec-type draft-mtp --spec-draft-n-max 2 $a > $O/${n}_$D.log 2>&1 & P=$!
  for i in $(seq 100); do curl -s localhost:8099/health | grep -q ok && break; sleep 1; done
  python3 -I acc.py prompts $D $O/${n}_$D.json & Q=$!
  h=0; while kill -0 $Q 2>/dev/null; do t=$(T); [ $t -gt $h ] && h=$t; [ $t -gt 88 ] && kill $Q; sleep 3; done
  echo "$n $D max ${h}C" >> $O/progress.txt; kill $P; wait $P 2>/dev/null
done
sed -n "/^python3 -I - /,/^P$/p" acc.sh > $O/cmp.sh; bash -c "O=$O D=$D; . $O/cmp.sh"
