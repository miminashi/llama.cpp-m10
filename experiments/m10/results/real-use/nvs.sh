n=$1; shift
export GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1 LLAMA_SPLIT_ATTN_REPLICAS=1 LLAMA_SPLIT_EXPERT_REPLICAS=1 NCCL_PROTO=LL NCCL_DEBUG=ERROR CUDA_VISIBLE_DEVICES=0,2,3,4,6,12,13,14 GGML_CUDA_DISABLE_GRAPHS=1
/usr/local/cuda/bin/nvprof --print-gpu-trace --csv --normalized-time-unit us --log-file $n.csv ~/llama.cpp-m10-ru/build-nccl/bin/llama-server -m ~/models/bench/Qwen3.6-35B-A3B-MTP-UD-Q4_K_XL.gguf -ngl 99 -sm tensor -fa on -c 131072 -np 1 --port 8099 -ub 1024 "$@" > $n.log 2>&1 & P=$!
for i in $(seq 100); do curl -s localhost:8099/health | grep -q ok && break; sleep 1; done
NP=1 python3 -I req.py prompts/code_4.txt q2/$n.json $n; NP=1 python3 -I req.py prompts/code_4.txt q2/$n.json $n; pkill -INT -P $P llama-server || kill -INT $P; wait $P
