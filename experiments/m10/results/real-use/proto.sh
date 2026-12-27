export GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1 LLAMA_SPLIT_ATTN_REPLICAS=1 LLAMA_SPLIT_EXPERT_REPLICAS=1 NCCL_DEBUG=ERROR CUDA_VISIBLE_DEVICES=0,2,3,4,6,12,13,14
B=~/llama.cpp-m10-ru/build-nccl/bin/llama-bench
one() { echo -n "$1: "; env $1 $B -m ~/models/bench/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf -ngl 99 -sm tensor -fa 1 -p 2048 -n 32 -ub 1024 -r 3 -o jsonl 2>/dev/null | grep -o "\"avg_ts\": [0-9.]*" | paste -sd" "; }
for p in "$@"; do one "$p"; done
