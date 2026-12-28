#!/bin/bash
# q4smoke.sh NAME "ENV=.. ENV=.." server args ; start the server, one short prompt with and without a cached prefix, print memory and speed
cd ~/ru; mkdir -p ~/q4/smoke; N=$1; E=$2; shift 2; L=~/q4/smoke/$N.log
export G=${G:-0,2,3,4,6,12,13,14}
env CUDA_VISIBLE_DEVICES=$G NCCL_DEBUG=ERROR $E ~/llama.cpp-m10-ru/build-nccl/bin/llama-server -m ~/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf -ngl 99 -fa on -c 131072 -np 1 --port 8099 "$@" > $L 2>&1 & P=$!
t0=$(date +%s); ok=0; for i in $(seq 300); do curl -s localhost:8099/health | grep -q ok && { ok=1; break; }; kill -0 $P 2>/dev/null || break; sleep 1; done
echo "$N started=$ok in $(($(date +%s)-t0)) s"
[ $ok = 1 ] && { NP=128 timeout 200 python3 -I req.py prompts/code_0.txt ~/q4/smoke/$N.json $N code 0; NP=128 timeout 200 python3 -I req.py prompts/prose_0.txt ~/q4/smoke/$N.p.json $N prose 0
nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | paste -sd' '; }
kill $P 2>/dev/null; wait $P 2>/dev/null
grep -iE "buffer size|error|abort|assert|warn|not supported|fused" $L | cut -c1-170 | sort | uniq -c | sort -rn | head -${H:-24}; echo SMOKE_DONE
