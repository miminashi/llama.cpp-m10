#!/bin/bash
# usage: bench.sh OUT ROUNDS "NAME=BUILD_DIR[,ENV=V...][;server args]" ... ; alternate servers with MTP, prompts in ~/ru/prompts, temp 0, 512 tokens
# DEPTHS="0 32 64" KINDS="code prose" CTX=131072 T0=50 ; the default args are -ub 512 and MTP K=2, later args win
set -u
D=$(cd "$(dirname "$0")" && pwd); OUT=$1; R=$2; shift 2; mkdir -p $OUT
G=${G:-0,2,3,4,6,12,13,14}
export GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1 LLAMA_SPLIT_ATTN_REPLICAS=1 LLAMA_SPLIT_EXPERT_REPLICAS=1 NCCL_PROTO=LL NCCL_DEBUG=ERROR CUDA_VISIBLE_DEVICES=$G
export M=${M:-$HOME/models/bench/Qwen3.6-35B-A3B-MTP-UD-Q4_K_XL.gguf}
tmax() { nvidia-smi -i $G --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1; }
for r in $(seq $R); do for s in "$@"; do
  n=${s%%=*}; v=${s#*=}; a=; [[ "$v" == *";"* ]] && { a=${v#*;}; v=${v%%;*}; }; b=${v%%,*}; e=; [ "$v" != "$b" ] && e=$(echo ${v#*,} | tr , ' ')
  while [ "$(tmax)" -gt ${T0:-50} ]; do sleep 3; done
  # a name that starts with "off" runs without MTP
  sp="--spec-type draft-mtp --spec-draft-n-max 2"; [[ $n = off* ]] && sp=
  env $e $b/bin/llama-server -m $M -ngl 99 -sm tensor -fa on -c ${CTX:-131072} -np 1 --port 8099 -ub 512 $sp $a > $OUT/${n}_r$r.log 2>&1 & P=$!
  ok=0; for i in $(seq 200); do curl -s localhost:8099/health | grep -q ok && { ok=1; break; }; kill -0 $P 2>/dev/null || break; sleep 2; done
  [ $ok = 1 ] || { echo "$n r=$r START_FAILED" >> $OUT/progress.txt; kill $P 2>/dev/null; wait $P 2>/dev/null; continue; }
  for d in ${DEPTHS:-0 32 64}; do for k in ${KINDS:-code prose}; do
    [ -e ~/v2/ABORT ] && { echo ABORT >> $OUT/progress.txt; kill $P; exit 3; }
    while [ "$(tmax)" -gt ${T0:-50} ]; do sleep 3; done
    python3 -I $D/req.py ${PROMPTS:-$D/prompts}/${k}_$d.txt $OUT/${n}_${k}${d}_r$r.json $n r=$r $k $d >> $OUT/progress.txt 2>&1 & Q=$!
    h=0; while kill -0 $Q 2>/dev/null; do t=$(tmax); [ $t -gt $h ] && h=$t; [ $t -gt 90 ] && { echo "HOT $t" >> $OUT/progress.txt; kill $Q $P; exit 4; }; sleep 2; done
    echo "   max ${h}C" >> $OUT/progress.txt
  done; done
  echo "$n r=$r mem $(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1) MiB" >> $OUT/progress.txt
  kill $P; wait $P 2>/dev/null
done; done
echo BENCH_DONE >> $OUT/progress.txt
