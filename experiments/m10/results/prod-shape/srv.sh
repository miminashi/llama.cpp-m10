#!/bin/bash
# llama-server in production shape: TTFT cold/cached by prompt length, per-GPU memory, -np 1/2/4 concurrency with K=0/2, power
set -u
B=${B:-~/llama.cpp-m10-lcd/build-nccl/bin}
M=${M:-~/models/bench/Qwen3.6-35B-A3B-MTP-UD-Q4_K_XL.gguf}
G=${G:-2,3,5,6,7,12,13,14}
CTX=${CTX:-131072}
D=$(cd "$(dirname "$0")" && pwd); OUT=${OUT:-$D/srv}; mkdir -p $OUT
PORT=8092
export GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1 NCCL_PROTO=LL NCCL_DEBUG=ERROR
cool() { while :; do t=$(nvidia-smi -i $G --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1); [ $t -le 65 ] && break; sleep 10; done; }
hot() { nvidia-smi -i $G --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1; }
NP=; SP=
trap 'kill $NP $SP 2>/dev/null' EXIT
for cfg in ${CFGS:-"1 0" "1 2" "2 0" "2 2" "4 0" "4 2"}; do
  set -- $cfg; NPAR=$1; K=$2; tag=np${NPAR}_k$K
  SPEC=""; [ $K -gt 0 ] && SPEC="--spec-type draft-mtp --spec-draft-n-max $K"
  cool
  CUDA_VISIBLE_DEVICES=$G $B/llama-server -m $M -ngl 99 -sm tensor -fa 1 -c $CTX -np $NPAR -b 4096 -ub 4096 --port $PORT --host 127.0.0.1 $SPEC > $OUT/server_$tag.log 2>&1 &
  SP=$!
  for i in $(seq 1 120); do curl -sf 127.0.0.1:$PORT/health >/dev/null && break; sleep 5; done
  nvidia-smi -i $G --query-gpu=index,memory.used --format=csv,noheader > $OUT/mem_$tag.csv
  nvidia-smi -i $G --query-gpu=timestamp,index,temperature.gpu,clocks.sm,power.draw --format=csv,noheader -l 2 > $OUT/gpu_$tag.csv &
  NP=$!
  python3 $D/srv_client.py $PORT $NPAR $D/prompt_long.txt > $OUT/req_$tag.txt 2>&1
  echo "max_temp $(hot)" >> $OUT/req_$tag.txt
  kill $NP $SP; wait $SP 2>/dev/null
  [ $(hot) -gt 90 ] && { echo ABORT >> $OUT/req_$tag.txt; exit 1; }
done
echo SRV_DONE >> $OUT/done.txt
