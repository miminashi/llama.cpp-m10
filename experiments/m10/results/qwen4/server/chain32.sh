# graph slots of the MTP context off and on, CUDA graphs made new or updated in place; no context, K=2
cd ~/q4/g; Q=$HOME/llama.cpp-m10-q4; G=0,2,3,4,6,12,13,14
while pgrep -f "^bash chain31.sh" > /dev/null; do sleep 2; done
bash build.sh $Q; grep -q "BUILD rc=0" <(tail -1 $Q/build.log; cmake --build $Q/build-nccl -t llama-server > /dev/null 2>&1 && echo "BUILD rc=0") || { echo BUILD_FAILED; echo CHAIN_DONE; exit 1; }
export M=$HOME/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1 LLAMA_SPLIT_ATTN_REPLICAS=1 LLAMA_SPLIT_EXPERT_REPLICAS=1 NCCL_PROTO=Simple NCCL_DEBUG=ERROR CUDA_VISIBLE_DEVICES=$G
T() { nvidia-smi -i $G --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1; }
n=0
for v in "LLAMA_GRAPH_SLOTS=1" "LLAMA_GRAPH_SLOTS=0" "LLAMA_GRAPH_SLOTS=0 GGML_CUDA_GRAPH_UPDATE=1" "LLAMA_GRAPH_SLOTS=1"; do n=$((n+1))
  while [ $(T) -gt 50 ]; do sleep 2; done
  env $v $Q/build-nccl/bin/llama-server -m $M -ngl 99 -sm tensor -fa on -c 131072 -np 1 --port 8099 -ub 1024 --spec-type draft-mtp --spec-draft-n-max 2 -lv 5 > s$n.log 2>&1 & P=$!
  for i in $(seq 90); do curl -s localhost:8099/health | grep -q ok && break; kill -0 $P || break; sleep 1; done
  echo "### $v"; python3 -I ksweep.py 3 2 ~/ru/prompts/{code,prose}_0.txt | cut -d' ' -f1,6-
  nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1
  kill $P; wait $P 2>/dev/null; python3 -I drafts.py s$n.log; grep -m3 -E "GGML_ASSERT|abort|terminate" s$n.log
done
echo CHAIN_DONE
