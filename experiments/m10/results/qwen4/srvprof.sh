#!/bin/bash
# srvprof.sh OUT BUILD PROMPT N_PREDICT ; nvprof trace of llama-server with MTP on 8 GPUs, without CUDA graphs
cd ~/q4/g; O=nv/$1; Q=$2; G=0,2,3,4,6,12,13,14; mkdir -p nv
T() { nvidia-smi -i $G --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1; }
while [ $(T) -gt 50 ]; do sleep 2; done
export GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1 LLAMA_SPLIT_ATTN_REPLICAS=1 LLAMA_SPLIT_EXPERT_REPLICAS=1 NCCL_PROTO=Simple NCCL_DEBUG=ERROR CUDA_VISIBLE_DEVICES=$G GGML_CUDA_DISABLE_GRAPHS=1
/usr/local/cuda/bin/nvprof --print-gpu-trace --csv --normalized-time-unit us --log-file $O.csv $Q/bin/llama-server -m ~/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf -ngl 99 -sm tensor -fa on -c 131072 -np 1 --port 8099 -ub 1024 --spec-type draft-mtp --spec-draft-n-max 2 > $O.log 2>&1 & N=$!
for i in $(seq 120); do curl -s localhost:8099/health | grep -q ok && break; kill -0 $N || exit 1; sleep 1; done
P=$(pgrep -P $N -f "bin/[l]lama-server")
( while kill -0 $P 2>/dev/null; do t=$(T); [ "$t" -gt 88 ] && { echo HOT $t; kill -INT $P; }; sleep 3; done ) &
NP=$4 python3 -I ~/ru/req.py $3 $O.json $1
kill -INT $P; wait $N
