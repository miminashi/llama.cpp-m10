# pp1.sh BUILD NAME RUNS PROMPT [server args]; prompt t/s per batch, optional MTP_PROF
N=$1; n=$2; R=$3; Q=$4; shift 4; mkdir -p q2
export GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1 LLAMA_SPLIT_ATTN_REPLICAS=1 LLAMA_SPLIT_EXPERT_REPLICAS=1 NCCL_PROTO=LL NCCL_DEBUG=ERROR CUDA_VISIBLE_DEVICES=0,2,3,4,6,12,13,14
while [ $(nvidia-smi -i $CUDA_VISIBLE_DEVICES --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1) -gt 52 ]; do sleep 2; done
$N/bin/llama-server -m ~/models/bench/Qwen3.6-35B-A3B-MTP-UD-Q4_K_XL.gguf -ngl 99 -sm tensor -fa on -c 131072 -np 1 --port 8099 -ub 1024 "$@" > q2/$n.log 2>&1 & P=$!
for i in $(seq 100); do curl -s localhost:8099/health | grep -q ok && break; sleep 1; done
for k in $(seq $R); do NP=1 python3 -I req.py prompts/$Q.txt q2/$n.json $n run$k; done; nvidia-smi -i 0 --query-gpu=memory.used,temperature.gpu --format=csv,noheader; kill $P; wait $P 2>/dev/null
grep "prompt processing" q2/$n.log | sed "s/.*n_tokens = *\([0-9]*\).* t = *\([0-9.]*\) s.*/\1 \2/" | awk "{ if (\$1<p) {p=0;q=0;print \"--\"} printf \"%d:%.0f \", \$1, (\$1-p)/(\$2-q); p=\$1; q=\$2 } END {print \"\"}"; grep PROF q2/$n.log | tail -4
