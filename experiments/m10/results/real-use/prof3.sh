export GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1 LLAMA_SPLIT_ATTN_REPLICAS=1 LLAMA_SPLIT_EXPERT_REPLICAS=1 NCCL_PROTO=LL NCCL_DEBUG=ERROR CUDA_VISIBLE_DEVICES=0,2,3,4,6,12,13,14
B=$1/bin; M=~/models/bench/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf
$B/llama-bench -m $M -ngl 99 -sm tensor -fa 1 -p ${P:-1,2,3,4} -n 0 -r 60 -o jsonl 2>/dev/null | grep -o "\"n_prompt\": [0-9]*\|\"avg_ns\": [0-9]*" | paste - - 
