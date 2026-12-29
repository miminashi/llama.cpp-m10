#!/bin/bash
# poll.sh BUILD ROUNDS ; one server, the same request with and without other programs that read the GPU state
cd ~/q4/g; Q=$1; G=0,2,3,4,6,12,13,14
export M=$HOME/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1 LLAMA_SPLIT_ATTN_REPLICAS=1 LLAMA_SPLIT_EXPERT_REPLICAS=1 NCCL_PROTO=Simple NCCL_DEBUG=ERROR CUDA_VISIBLE_DEVICES=$G
$Q/bin/llama-server -m $M -ngl 99 -sm tensor -fa on -c 131072 -np 1 --port 8099 -ub 1024 --spec-type draft-mtp --spec-draft-n-max 2 > poll.log 2>&1 & P=$!
for i in $(seq 90); do curl -s localhost:8099/health | grep -q ok && break; sleep 1; done
L=
trap 'kill $P $L 2>/dev/null' EXIT
for r in $(seq $2); do for v in none smi2 smi0; do
  L=
  case $v in
    smi2) ( while :; do nvidia-smi -i $G --query-gpu=temperature.gpu --format=csv,noheader > /dev/null; sleep 2; done ) & L=$! ;;
    smi0) ( while :; do nvidia-smi -i $G --query-gpu=temperature.gpu --format=csv,noheader > /dev/null; done ) & L=$! ;;
  esac
  NP=256 python3 -I ~/ru/req.py ~/ru/prompts/code_0.txt /dev/null $v r=$r nvtop=$(pgrep -c nvtop)
  [ -n "$L" ] && { kill $L; wait $L 2>/dev/null; }
  t=$(nvidia-smi -i $G --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1); [ $t -gt 80 ] && { echo HOT $t; exit 1; }
done; done
time nvidia-smi -i $G --query-gpu=temperature.gpu --format=csv,noheader > /dev/null
