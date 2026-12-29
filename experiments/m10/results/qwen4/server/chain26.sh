cd ~/q4/g; Q=$HOME/llama.cpp-m10-q4; G=0,2,3,4,6,12,13,14; OLD=$HOME/q4/bins/idx/build-nccl
while pgrep -f "bash chain2[4].sh" > /dev/null; do sleep 2; done
grep -q "op test.*FAIL 0" chain24.out || exit 1
mkdir -p $OLD && cp -a $Q/build-nccl/bin $OLD/
bash build.sh $Q || { grep -A6 "error" $Q/build.log | head -40; exit 1; }
B=$Q/build-nccl/bin/test-backend-ops
CUDA_VISIBLE_DEVICES=10 timeout 300 $B test -b CUDA0 -p "n_pick=.*n_group=" > op_tr.txt 2>&1 &
CUDA_VISIBLE_DEVICES=11 timeout 100 $B perf -b CUDA0 -p "n_pick=8192.*n_group=" 2>&1 | grep "n_group" | cut -c1-200
wait; echo "op test: $(tail -1 op_tr.txt) FAIL $(grep -c FAIL op_tr.txt) OK $(grep -c OK op_tr.txt)"; grep FAIL op_tr.txt | head -5
grep -q FAIL op_tr.txt && exit 1
bash kld.sh k_new3 $Q 2>&1 | tail -2 | cut -c1-420
export M=$HOME/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1 LLAMA_SPLIT_ATTN_REPLICAS=1 LLAMA_SPLIT_EXPERT_REPLICAS=1 NCCL_PROTO=Simple NCCL_DEBUG=ERROR CUDA_VISIBLE_DEVICES=$G
T() { nvidia-smi -i $G --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1; }
for d in 32 64; do
  while [ $(T) -gt 50 ]; do sleep 2; done
  $Q/build-nccl/bin/llama-server -m $M -ngl 99 -sm tensor -fa on -c 131072 -np 1 --port 8099 -ub 1024 --spec-type draft-mtp --spec-draft-n-max 2 > ks_rk.log 2>&1 & P=$!
  ( while kill -0 $P 2>/dev/null; do t=$(T); [ "$t" -gt 88 ] && { echo HOT $t; kill $P; }; sleep 3; done ) &
  for i in $(seq 90); do curl -s localhost:8099/health | grep -q ok && break; kill -0 $P || break; sleep 1; done
  python3 -I ksweep.py 3 2 ~/ru/prompts/{code,prose}_$d.txt
  kill $P; wait $P 2>/dev/null
done
echo CHAIN_DONE
