export GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1 LLAMA_SPLIT_ATTN_REPLICAS=1 NCCL_PROTO=LL NCCL_DEBUG=ERROR CUDA_VISIBLE_DEVICES=0,2,3,4,6,12,13,14
for c in lcd:0:1 pp:0:0 pp:0:1 pp:1:1; do
  IFS=: read b e m <<< $c
  while [ "$(nvidia-smi -i $CUDA_VISIBLE_DEVICES --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1)" -gt 60 ]; do sleep 3; done
  GGML_CUDA_MMID_BATCH=$m LLAMA_SPLIT_EXPERT_REPLICAS=$e ~/llama.cpp-m10-$b/build-nccl/bin/llama-server -m ~/models/bench/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf -ngl 99 -sm tensor -fa on -c 16384 -np 1 --port 8099 > ~/lc3/prb.log 2>&1 & p=$!
  for i in $(seq 100); do curl -s localhost:8099/health | grep -q ok && break; sleep 2; done
  echo "== build=$b replicas=$e batch_kernel=$m"; python3 ~/lc3/prb.py
  kill $p; wait $p 2>/dev/null
done
