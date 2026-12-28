# usage: q4nv.sh OUT NPROMPT RUNS [bench args]
O=~/q4/nv/$1; P=$2; R=$3; shift 3; mkdir -p ~/q4/nv; G=${G:-0,2,3,4,6,12,13,14}
while [ $(nvidia-smi -i $G --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1) -gt 50 ]; do sleep 2; done
export GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1 LLAMA_SPLIT_ATTN_REPLICAS=1 LLAMA_SPLIT_EXPERT_REPLICAS=1 NCCL_PROTO=Simple NCCL_DEBUG=ERROR CUDA_VISIBLE_DEVICES=$G GGML_CUDA_DISABLE_GRAPHS=1
/usr/local/cuda/bin/nvprof --print-gpu-trace --csv --normalized-time-unit us --log-file $O.csv ~/llama.cpp-m10-ru/build-nccl/bin/llama-bench -m ~/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf -ngl 99 -sm tensor -fa 1 -p $P -n 0 -r $R -o md "$@" > $O.txt 2>&1
tail -4 $O.txt; python3 -I ~/q4/q4nv.py $O.csv $(($R/2)) | tee $O.sum
