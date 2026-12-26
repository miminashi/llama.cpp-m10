export GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1 LLAMA_SPLIT_ATTN_REPLICAS=1 NCCL_PROTO=LL NCCL_DEBUG=ERROR CUDA_VISIBLE_DEVICES=0,2,3,4,6,12,13,14
for e in 0 1; do
  while [ "$(nvidia-smi -i $CUDA_VISIBLE_DEVICES --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1)" -gt 60 ]; do sleep 3; done
  LLAMA_SPLIT_EXPERT_REPLICAS=$e ~/llama.cpp-m10-pp/build-nccl/bin/llama-server -m ~/models/bench/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf -ngl 99 -sm tensor -fa on -c 131072 -np 1 --port 8099 > ~/lc3/vram$e.log 2>&1 & p=$!
  for i in $(seq 100); do curl -s localhost:8099/health | grep -q ok && break; sleep 2; done
  python3 - <<'P'
import json,urllib.request
d=json.dumps({'prompt':'The quick brown fox '*600,'n_predict':32,'temperature':0}).encode()
r=json.load(urllib.request.urlopen(urllib.request.Request('http://localhost:8099/completion',d,{'Content-Type':'application/json'}),timeout=200)); print(r['timings']['prompt_n'],r['timings']['prompt_per_second'],r['timings']['predicted_per_second'])
P
  echo "replicas=$e $(nvidia-smi -i $CUDA_VISIBLE_DEVICES --query-gpu=memory.used --format=csv,noheader | tr '\n' ' ')"; grep -E "load.*time|model loaded" ~/lc3/vram$e.log | tail -2
  kill $p; wait $p 2>/dev/null
done
