#!/bin/bash
# lb.sh OUT "NAME=BUILD_DIR[,ENV=V...]" ... ; llama-bench on 8 GPUs, builds in turn. R rounds, DEPTHS, A = extra args
O=$1; shift; mkdir -p $O; G=${G:-0,2,3,4,6,12,13,14}; M=${M:-$HOME/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf}
export GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1 LLAMA_SPLIT_ATTN_REPLICAS=1 LLAMA_SPLIT_EXPERT_REPLICAS=1 NCCL_PROTO=Simple NCCL_DEBUG=ERROR CUDA_VISIBLE_DEVICES=$G
tmax() { nvidia-smi -i $G --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1; }
for r in $(seq ${R:-1}); do for d in ${DEPTHS:-0 32768}; do for s in "$@"; do n=${s%%=*}; v=${s#*=}; b=${v%%,*}; e=; [ "$v" != "$b" ] && e=$(echo ${v#*,} | tr , ' ')
  while [ $(tmax) -gt 50 ]; do sleep 2; done
  env $e $b/build-nccl/bin/llama-bench -m $M -ngl 99 -sm tensor -fa 1 -p ${P:-512} -n ${N:-64} -d $d -r ${REP:-2} $A -o jsonl > $O/${n}_d${d}_r$r.jsonl 2> $O/${n}_d${d}_r$r.log & p=$!
  h=0; while kill -0 $p 2>/dev/null; do t=$(tmax); [ $t -gt $h ] && h=$t; [ $t -gt 90 ] && kill $p; sleep 1; done; wait $p; c=$?
  echo "$n d=$d r=$r rc=$c max ${h}C $(grep -oE '"(n_prompt|n_gen|avg_ts)": [0-9.]+' $O/${n}_d${d}_r$r.jsonl | sed 's/"//g' | paste -sd' ')"
done; done; done; echo LB_DONE
