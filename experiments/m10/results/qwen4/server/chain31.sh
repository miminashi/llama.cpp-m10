# CUDA graphs on and off, K=2, no context: is the slow first generation caused by the captured graphs?
cd ~/q4/g; Q=$HOME/llama.cpp-m10-q4; G=0,2,3,4,6,12,13,14
while pgrep -f "^bash chain30.sh" > /dev/null; do sleep 2; done
export M=$HOME/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1 LLAMA_SPLIT_ATTN_REPLICAS=1 LLAMA_SPLIT_EXPERT_REPLICAS=1 NCCL_PROTO=Simple NCCL_DEBUG=ERROR CUDA_VISIBLE_DEVICES=$G
T() { nvidia-smi -i $G --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1; }
n=0
for v in A=0 GGML_CUDA_DISABLE_GRAPHS=1 A=0 GGML_CUDA_DISABLE_GRAPHS=1; do n=$((n+1))
  while [ $(T) -gt 50 ]; do sleep 2; done
  env $v $Q/build-nccl/bin/llama-server -m $M -ngl 99 -sm tensor -fa on -c 131072 -np 1 --port 8099 -ub 1024 --spec-type draft-mtp --spec-draft-n-max 2 > g$n.log 2>&1 & P=$!
  for i in $(seq 90); do curl -s localhost:8099/health | grep -q ok && break; sleep 1; done
  echo "### $v"; python3 -I ksweep.py 4 2 ~/ru/prompts/{code,prose}_0.txt | cut -d' ' -f1,6-
  kill $P; wait $P 2>/dev/null
  grep -oE "tg_3s = +[0-9.]+" g$n.log | awk '{printf "%s ",$3}END{print ""}'
done
echo CHAIN_DONE
