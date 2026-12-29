#!/bin/bash
# nvd.sh OUT BUILD "BENCH ARGS" ; nvprof trace of llama-bench on 8 GPUs without CUDA graphs. Then nvd.py for each "N [LAST]"
O=~/q4/g/nv/$1; B=$2; mkdir -p ~/q4/g/nv; G=${G:-0,2,3,4,6,12,13,14}
while [ $(nvidia-smi -i $G --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1) -gt 50 ]; do sleep 2; done
export GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1 LLAMA_SPLIT_ATTN_REPLICAS=1 LLAMA_SPLIT_EXPERT_REPLICAS=1 NCCL_PROTO=Simple NCCL_DEBUG=ERROR CUDA_VISIBLE_DEVICES=$G GGML_CUDA_DISABLE_GRAPHS=1 $E
/usr/local/cuda/bin/nvprof --print-gpu-trace --csv --normalized-time-unit us --log-file $O.csv $B/build-nccl/bin/llama-bench -m ~/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf -ngl 99 -sm tensor -fa 1 -r 1 --no-warmup -o md $3 > $O.txt 2>&1
grep qwen4 $O.txt; for a in "${@:4}"; do echo "-- $a"; python3 -I ~/q4/g/nvd.py $O.csv $a; done | tee $O.sum
