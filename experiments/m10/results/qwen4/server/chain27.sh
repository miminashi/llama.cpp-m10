# baseline build at 32k and 64k, code and prose
cd ~/q4/g; G=0,2,3,4,6,12,13,14; B=$HOME/llama.cpp-m10-ru/build-nccl
while pgrep -f "bash chain2[6].sh" > /dev/null; do sleep 2; done
export M=$HOME/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1 LLAMA_SPLIT_ATTN_REPLICAS=1 LLAMA_SPLIT_EXPERT_REPLICAS=1 NCCL_PROTO=Simple NCCL_DEBUG=ERROR CUDA_VISIBLE_DEVICES=$G
T() { nvidia-smi -i $G --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1; }
for d in 32 64; do
  while [ $(T) -gt 50 ]; do sleep 2; done
  $B/bin/llama-server -m $M -ngl 99 -sm tensor -fa on -c 131072 -np 1 --port 8099 -ub 512 --spec-type draft-mtp --spec-draft-n-max 2 > ks_base.log 2>&1 & P=$!
  ( while kill -0 $P 2>/dev/null; do t=$(T); [ "$t" -gt 88 ] && { echo HOT $t; kill $P; }; sleep 3; done ) &
  for i in $(seq 90); do curl -s localhost:8099/health | grep -q ok && break; kill -0 $P || break; sleep 1; done
  python3 -I ksweep.py 3 2 ~/ru/prompts/{code,prose}_$d.txt
  kill $P; wait $P 2>/dev/null
done
echo CHAIN_DONE
