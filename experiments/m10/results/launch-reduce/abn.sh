#!/bin/bash
# pp512/tg128 on N=8 for several configs, order rotated each round. CFGS = "name=bindir[,VAR=val...] ...", NR = rounds, TAG = output subdir
export NCCL_PROTO=LL NCCL_DEBUG=ERROR GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1
G=${G:-0,1,2,3,4,5,6,7}
NR=${NR:-3}
OUT=$HOME/lr/ab_${TAG:-x}; mkdir -p $OUT
M=$HOME/models/bench/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf
read -ra C <<< "$CFGS"
maxtemp() { nvidia-smi -i $G --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1; }
n=${#C[@]}
for r in $(seq 1 $NR); do
  for k in $(seq 0 $((n - 1))); do
    c=${C[$(( (k + r - 1) % n ))]}
    name=${c%%=*}; rest=${c#*=}; IFS=, read -ra parts <<< "$rest"; bin=${parts[0]}
    f=$OUT/${name}_r$r
    [ -s $f.jsonl ] && continue
    [ -e $HOME/v2/ABORT ] && { echo ABORTED >> $OUT/progress.txt; exit 3; }
    until [ "$(maxtemp)" -le 65 ]; do sleep 5; done
    echo "$(date +%T) r$r $name $(maxtemp)C" >> $OUT/progress.txt
    env "${parts[@]:1}" CUDA_VISIBLE_DEVICES=$G LD_LIBRARY_PATH=$bin timeout 1500 $bin/llama-bench -m $M -sm tensor -p 512 -n 128 -ngl 99 -fa 1 -r 3 -o jsonl > $f.jsonl 2> $f.err
    echo "  exit $? max $(maxtemp)C" >> $OUT/progress.txt
  done
done
echo AB_DONE >> $OUT/progress.txt
