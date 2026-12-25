#!/bin/bash
# usage: G=0,...,7 M=<mtp gguf> OUT=dir run.sh ; llama-server MTP K in $KS, 6 prompts, temp 0 and 0.6
set -u
B=${B:-~/llama.cpp-m10-kq/build-nccl/bin}
D=$(cd "$(dirname "$0")" && pwd)
OUT=${OUT:-$D/out}; mkdir -p $OUT
PORT=${PORT:-8090}
export GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1 NCCL_PROTO=LL NCCL_DEBUG=ERROR
cool() { while :; do t=$(nvidia-smi -i $G --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1); [ $t -le 65 ] && break; sleep 10; done; }
for round in 1 2; do
for K in ${KS:-0 2}; do
  SPEC=""; [ $K -gt 0 ] && SPEC="--spec-type draft-mtp --spec-draft-n-max $K"
  cool
  CUDA_VISIBLE_DEVICES=$G $B/llama-server -m $M -ngl 99 -sm tensor -fa 1 -c 4096 -np 1 --port $PORT --host 127.0.0.1 $SPEC > $OUT/server_r${round}_k$K.log 2>&1 &
  SP=$!
  for i in $(seq 1 120); do curl -sf 127.0.0.1:$PORT/health >/dev/null && break; sleep 5; done
  for temp in 0 0.6; do
  for p in code prose tool ja math json; do
    f=$OUT/r${round}_k${K}_t${temp}_$p.json
    python3 - "$D/prompt_$p.txt" $PORT $temp $round > $f <<'PY'
import json,sys,urllib.request
txt=open(sys.argv[1]).read()
req={"messages":[{"role":"user","content":txt}],"temperature":float(sys.argv[3]),"top_p":0.95,"top_k":20,"seed":int(sys.argv[4]),"max_tokens":256,"chat_template_kwargs":{"enable_thinking":False}}
r=urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{sys.argv[2]}/v1/chat/completions",json.dumps(req).encode(),{"Content-Type":"application/json"}),timeout=1200)
print(r.read().decode())
PY
    echo "r=$round K=$K t=$temp $p $(python3 -c "import json;d=json.load(open('$f'));t=d['timings'];print(t['predicted_n'],round(t['predicted_per_second'],2),t.get('draft_n',0),t.get('draft_n_accepted',0))")" >> $OUT/summary.txt
    hot=$(nvidia-smi -i $G --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1)
    if [ $hot -gt 90 ]; then echo "ABORT temp $hot" >> $OUT/summary.txt; kill $SP; exit 1; fi
  done
  done
  kill $SP; wait $SP 2>/dev/null
done
done
echo SPEC_DONE >> $OUT/summary.txt
