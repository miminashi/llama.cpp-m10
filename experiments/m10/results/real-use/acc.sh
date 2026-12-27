#!/bin/bash
# acc.sh OUT DEPTH ; acceptance of base and new over 48 continuations at one depth
O=$1; D=$2; mkdir -p $O; cd ~/ru; G=0,2,3,4,6,12,13,14
export GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1 LLAMA_SPLIT_ATTN_REPLICAS=1 LLAMA_SPLIT_EXPERT_REPLICAS=1 NCCL_DEBUG=ERROR CUDA_VISIBLE_DEVICES=$G
for n in base new; do b=~/llama.cpp-m10-pp/build-nccl; a="-ub 512"; export NCCL_PROTO=LL; [ $n = new ] && { b=~/llama.cpp-m10-ru/build-nccl; a="-ub 1344 -b 2688"; export NCCL_PROTO=Simple; }
  while [ $(nvidia-smi -i $G --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1) -gt 50 ]; do sleep 2; done
  $b/bin/llama-server -m ~/models/bench/Qwen3.6-35B-A3B-MTP-UD-Q4_K_XL.gguf -ngl 99 -sm tensor -fa on -c 131072 -np 1 --port 8099 --spec-type draft-mtp --spec-draft-n-max 2 $a > $O/${n}_$D.log 2>&1 & P=$!
  for i in $(seq 100); do curl -s localhost:8099/health | grep -q ok && break; sleep 1; done
  python3 -I acc.py prompts $D $O/${n}_$D.json & Q=$!
  h=0; while kill -0 $Q 2>/dev/null; do t=$(nvidia-smi -i $G --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1); [ $t -gt $h ] && h=$t; [ $t -gt 88 ] && kill $Q; sleep 3; done
  echo "$n $D max ${h}C" >> $O/progress.txt; kill $P; wait $P 2>/dev/null
done
python3 -I - $O $D <<'P' | tee -a $O/progress.txt
import json,sys,statistics as st
o,d=sys.argv[1:]; a,b=(json.load(open(f'{o}/{n}_{d}.json')) for n in ('base','new'))
r=lambda v: sum(x[2] for x in v)/sum(x[3] for x in v)
df=[y[2]/y[3]-x[2]/x[3] for x,y in zip(a,b)]
print(f'depth {d}k n {len(df)} acc base {r(a):.4f} new {r(b):.4f} paired diff {st.mean(df)*100:+.2f} +- {st.stdev(df)/len(df)**.5*100:.2f} pt; gen t/s {st.mean(x[4] for x in a):.2f} -> {st.mean(x[4] for x in b):.2f}; cached prompt_n {a[5][5]} {b[5][5]}')
P
