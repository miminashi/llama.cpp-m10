#!/bin/bash
cd ~; L=/home/llm/llama.cpp-m10-lc/build-nccl; R=/home/llm/llama.cpp-m10-rmv/build-nccl
DEPTHS=0 bash lc/ab.sh /home/llm/lc/ab2 2 base=$R off=$L
bash lc/server.sh $R /home/llm/lc/srv0 > lc/srv0.txt 2>&1
sleep 5
G=0,2,3,4,6,12,13,14
export NCCL_PROTO=LL NCCL_DEBUG=ERROR GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1 CUDA_VISIBLE_DEVICES=$G
for v in base rep; do
  B=$R; X=; [ $v = rep ] && B=$L && X=LLAMA_SPLIT_ATTN_REPLICAS=1
  env $X $B/bin/llama-server -m ~/models/bench/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf -ngl 99 -sm tensor -fa on -c 131072 -np 1 --port 8099 > lc/mem_$v.log 2>&1 & P=$!
  for i in $(seq 200); do curl -s localhost:8099/health | grep -q ok && break; sleep 2; done
  echo "$v $(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr '\n' ' ')" >> lc/mem.txt
  kill $P; wait $P; sleep 4
done
