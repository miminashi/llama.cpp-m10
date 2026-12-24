#!/bin/bash
# MTP draft check via llama-server (K=2), 8 GPUs tensor: A = m10-opt (lr) + MTP model, B = router-mv (rmv) + MTP model, C = router-mv + MTP model with F16 router
export NCCL_PROTO=LL NCCL_DEBUG=ERROR GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1
M0=$HOME/models/bench/Qwen3.6-35B-A3B-MTP-UD-Q4_K_XL.gguf
MF=$HOME/models/requant/35B-A3B-MTP-UD-rf16.gguf
D=$(cd "$(dirname "$0")" && pwd)
OUT=$HOME/rmv/mtp${OUTD:+_$OUTD}; mkdir -p $OUT
G=0,1,2,3,4,5,6,7
PORT=8093
maxtemp() { nvidia-smi -i $G --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1; }
for r in ${ROUNDS:-1}; do
  if [ $r -eq 1 ]; then bo="A B C"; else bo="C B A"; fi
  for b in $bo; do
    [ -e $HOME/v2/ABORT ] && { echo ABORTED >> $OUT/summary.txt; exit 3; }
    d=rmv; M=$M0; [ $b = A ] && d=lr; [ $b = C ] && M=$MF
    until [ "$(maxtemp)" -le 65 ]; do sleep 5; done
    CUDA_VISIBLE_DEVICES=$G $HOME/llama.cpp-m10-$d/build-nccl/bin/llama-server -m $M -ngl 99 -sm tensor -fa 1 -c 4096 -np 1 --port $PORT --host 127.0.0.1 --spec-type draft-mtp --spec-draft-n-max 2 > $OUT/server_${b}_r$r.log 2>&1 &
    SP=$!
    for i in $(seq 1 120); do curl -sf 127.0.0.1:$PORT/health >/dev/null && break; sleep 5; done
    for p in code prose tool; do
      python3 - "$D/prompt_$p.txt" $PORT > $OUT/${b}_r${r}_$p.json <<'PY'
import json,sys,urllib.request
txt=open(sys.argv[1]).read()
req={"messages":[{"role":"user","content":txt}],"temperature":0,"max_tokens":256,"chat_template_kwargs":{"enable_thinking":False}}
r=urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{sys.argv[2]}/v1/chat/completions",json.dumps(req).encode(),{"Content-Type":"application/json"}),timeout=1200)
print(r.read().decode())
PY
      echo "$b r$r $p $(python3 -c "import json,sys,hashlib;d=json.load(open('$OUT/${b}_r${r}_$p.json'));t=d['timings'];c=d['choices'][0]['message']['content'];print(t['predicted_n'],round(t['predicted_per_second'],2),t.get('draft_n',0),t.get('draft_n_accepted',0),hashlib.md5(c.encode()).hexdigest()[:8])")" >> $OUT/summary.txt
    done
    kill $SP; wait $SP 2>/dev/null
  done
done
echo MTP_DONE >> $OUT/summary.txt
