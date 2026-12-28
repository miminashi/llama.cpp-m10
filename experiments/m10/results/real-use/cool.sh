#!/bin/bash
# cool.sh NAME SECONDS ; continuous load of the final build (uncached 32k prompt + 512 tokens, code and prose in turn), highest GPU temperature every 5 s in cool/NAME.csv
N=$1; S=$2; cd ~/ru; mkdir -p cool; G=0,2,3,4,6,12,13,14
export GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1 LLAMA_SPLIT_ATTN_REPLICAS=1 LLAMA_SPLIT_EXPERT_REPLICAS=1 NCCL_PROTO=Simple NCCL_DEBUG=ERROR CUDA_VISIBLE_DEVICES=$G
tq() { nvidia-smi -i $G --query-gpu=temperature.gpu --format=csv,noheader | paste -sd,; }
tm() { tq | tr , '\n' | sort -n | tail -1; }
while [ $(tm) -gt ${T0:-40} ]; do sleep 2; done
~/llama.cpp-m10-ru/build-nccl/bin/llama-server -m ~/models/bench/Qwen3.6-35B-A3B-MTP-UD-Q4_K_XL.gguf -ngl 99 -sm tensor -fa on -c 131072 -np 1 --port 8099 -ub 1344 -b 2688 --spec-type draft-mtp --spec-draft-n-max 2 > cool/$N.log 2>&1 & P=$!
for i in $(seq 100); do curl -s localhost:8099/health | grep -q ok && break; sleep 1; done
t0=$(date +%s); rm -f cool/$N.csv
( while :; do for k in code prose; do python3 -I req.py prompts/${k}_32.txt /dev/null $N $k; done; done ) >> cool/$N.txt 2>&1 & Q=$!
r="time is up"; while [ $(($(date +%s) - t0)) -lt $S ]; do t=$(tq); echo "$(($(date +%s) - t0)),$t" >> cool/$N.csv; [ $(echo $t | tr , '\n' | sort -n | tail -1) -ge 88 ] && { r=HOT; break; }; sleep 5; done
kill $Q; pkill -P $Q; kill $P; wait 2>/dev/null
python3 -I - cool/$N.csv "$N" "$r" <<'P' | tee -a cool/progress.txt
import sys
v=[list(map(int,l.split(','))) for l in open(sys.argv[1])]
m=[(x[0],max(x[1:])) for x in v]; e=[b for a,b in m if a>=m[-1][0]-120]
print(sys.argv[2],sys.argv[3],'seconds',m[-1][0],'max',max(b for a,b in m),'mean of the last 2 min',round(sum(e)/len(e),1),'per GPU max',[max(x[i] for x in v) for i in range(1,9)],'at 1..10 min',[max([b for a,b in m if 60*k-60<=a<60*k] or [0]) for k in range(1,11)])
P
