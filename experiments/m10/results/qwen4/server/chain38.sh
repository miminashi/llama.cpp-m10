# why the acceptance drops at 32k and 64k: small-batch KLD, graph slots on/off, -ub swapped between the builds
cd ~/q4/g; Q=$HOME/llama.cpp-m10-q4; R=$HOME/llama.cpp-m10-ru; G=0,2,3,4,6,12,13,14
while pgrep -f "^bash chain3[567].sh" > /dev/null; do sleep 5; done
export GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1 LLAMA_SPLIT_ATTN_REPLICAS=1 LLAMA_SPLIT_EXPERT_REPLICAS=1 NCCL_PROTO=Simple NCCL_DEBUG=ERROR CUDA_VISIBLE_DEVICES=$G
M=$HOME/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
T() { nvidia-smi -i $G --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1; }
watch_t() { h=0; while kill -0 $1 2>/dev/null; do t=$(T); [ $t -gt $h ] && h=$t; [ $t -gt 88 ] && kill $1; sleep 2; done; }
rm -rf a38; mkdir -p a38
sed 's/for i, q in enumerate(Q):/for i, q in enumerate(Q[:int(sys.argv[4])]):/' ~/ru/acc.py > a38/accn.py
kld() { while [ $(T) -gt 50 ]; do sleep 2; done
  $2/build-nccl/bin/llama-perplexity -m $M -ngl 99 -fa 1 -sm tensor --kl-divergence --kl-divergence-base ~/q4/kldref/8192.kld -c 8192 --chunks 2 -b 2048 -ub $3 > a38/kld_$1_$3.log 2>&1 & p=$!; watch_t $p; wait $p
  echo "kld $1 ub $3 rc=$? max ${h}C $(grep -E '^Mean|^Maximum|same top|Final' a38/kld_$1_$3.log | tr -s ' ' | paste -sd' ')"; }
acc() { n=$1; b=$2; ub=$3; nq=$4; while [ $(T) -gt 50 ]; do sleep 2; done
  $b/build-nccl/bin/llama-server -m $M -ngl 99 -sm tensor -fa on -c 131072 -np 1 --port 8099 --spec-type draft-mtp --spec-draft-n-max 2 -ub $ub > a38/$n.log 2>&1 & P=$!
  for i in $(seq 150); do curl -s localhost:8099/health | grep -q ok && break; kill -0 $P || break; sleep 1; done
  python3 -I a38/accn.py ~/ru/prompts 32 a38/$n.json $nq & p=$!; watch_t $p; wait $p; echo "acc $n rc=$? max ${h}C"; kill $P; wait $P 2>/dev/null
  python3 -I - a38/$n.json a35/base_32.json a35/new_32.json <<'P'
import json,sys
a,b,n=({(x[0],x[1]):x for x in json.load(open(f))} for f in sys.argv[1:]); r=lambda d:sum(d[k][2] for k in a)/sum(d[k][3] for k in a)
print(f'  n {len(a)} this {r(a):.4f} base {r(b):.4f} new {r(n):.4f}; same counts as base {sum(a[k][2:4]==b[k][2:4] for k in a)} as new {sum(a[k][2:4]==n[k][2:4] for k in a)}', flush=True)
P
}
kld base $R 3; kld new $Q 3; kld new $Q 1
LLAMA_GRAPH_SLOTS=0 acc new_noslot $Q 1024 6
acc new_repeat $Q 1024 6
acc new_ub512 $Q 512 24
acc base_ub1024 $R 1024 24
echo CHAIN_DONE
