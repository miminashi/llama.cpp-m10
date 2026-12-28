#!/bin/bash
# final.sh PART... ; judged numbers of the final build: kld | bench | tg | ops
N=$HOME/llama.cpp-m10-ru/build-nccl; A=$HOME/llama.cpp-m10-pp/build-nccl; W=$HOME/ru/final; mkdir -p $W/kld $W/ops; cd ~/ru
export GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1 LLAMA_SPLIT_ATTN_REPLICAS=1 LLAMA_SPLIT_EXPERT_REPLICAS=1 NCCL_DEBUG=ERROR
G=0,2,3,4,6,12,13,14; M=$HOME/models/bench/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf
cool() { while [ $(nvidia-smi -i $G --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1) -gt 50 ]; do sleep 2; done; }
kld() { # NAME BUILD PROTO TEST args
  cool; NCCL_PROTO=$3 CUDA_VISIBLE_DEVICES=$G $2/bin/llama-perplexity -ngl 99 -fa 1 -m $M -sm tensor --kl-divergence "${@:5}" > $W/kld/$1_$4.log 2>&1
  echo "$1 $4 $(grep -E '^Mean +KLD|^Mean +PPL|^Maximum KLD|same top' $W/kld/$1_$4.log | tr -s ' \n' ' ')" >> $W/kld.txt; }
for p in "$@"; do case $p in
  kld) rm -f $W/kld.txt
    kld new $N Simple short -c 512 --chunks 40 -b 2688 -ub 1344 --kl-divergence-base ~/sn/layer.kld
    kld new $N Simple deep -c 8192 --chunks 2 -b 2688 -ub 1344 --kl-divergence-base ~/lc/layer8192.kld
    for n in base new; do b=$A; q=LL; [ $n = new ] && { b=$N; q=Simple; }
      kld $n $b $q few -c 6144 --chunks 2 -b 512 -ub 4 --kl-divergence-base ~/lc/layer6144.kld; done ;;
  bench) bash bench.sh final/bench ${R:-3} "base=$A" "new=$N,NCCL_PROTO=Simple;-ub 1344 -b 2688" ;;
  tg) for r in 1 2 3; do for d in 0 32768 65536; do for n in base new; do b=$A; q=LL; u="-ub 512"; [ $n = new ] && { b=$N; q=Simple; u="-ub 1344 -b 2688"; }
      cool; echo "$n $d $(NCCL_PROTO=$q CUDA_VISIBLE_DEVICES=$G $b/bin/llama-bench -m $M -ngl 99 -sm tensor -fa 1 -p 0 -n 128 -d $d $u -r 2 -o jsonl 2>/dev/null | grep -o '"avg_ts": [0-9.]*')" >> $W/tg.txt; done; done; done ;;
  ops) B=$N/bin/test-backend-ops; O=$W/ops; rm -f $O/sum.txt
    { echo MUL_MAT_nonvfp4; CUDA_VISIBLE_DEVICES=2 $B --list-ops 2>/dev/null | grep -E "^ *[A-Z_0-9]+$" | tr -d " "; } > $O/list
    one() { op=$1; g=(${OPS_GPUS:-1 2 6 12 14 4}); i=$(($2 - 1)); a=(-o $op); [ $op = MUL_MAT_nonvfp4 ] && a=(-o MUL_MAT -p '^(?!.*nvfp4)')
      CUDA_VISIBLE_DEVICES=${g[$i]} timeout 1800 $B test -b CUDA0 "${a[@]}" 2>&1 | sed 's/\x1b\[[0-9;]*m//g' > $O/$op.txt
      echo "$op ok=$(grep -c 'OK$' $O/$op.txt) fail=$(grep -c 'FAIL$' $O/$op.txt)" >> $O/sum.txt; }
    export -f one; export B O; xargs -P ${OPS_JOBS:-6} --process-slot-var=SLOT -I{} bash -c 'one {} $((SLOT+1))' < $O/list ;;
esac; echo "$p DONE $(date +%T)" >> $W/done.txt; done
