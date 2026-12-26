#!/bin/bash
# final build: KLD, server check, A/B with 3 rounds, all op tests
N=$HOME/llama.cpp-m10-pp/build-nccl; B=$N/bin/test-backend-ops; W=$HOME/lc3/final; O=$W/ops; mkdir -p $O
export LLAMA_SPLIT_ATTN_REPLICAS=1
export LLAMA_SPLIT_EXPERT_REPLICAS=1
T0=50 bash ~/lc/kld.sh $N $W/kld "short deep few"
RR=2 DEPTHS="0 32768 65536" bash ~/lc3/ab.sh $W/ab 3 base=$HOME/llama.cpp-m10-lcd/build-nccl new=$N
bash ~/lc/server.sh $N $W/srv > $W/srv.txt 2>&1
{ echo MUL_MAT_nonvfp4; CUDA_VISIBLE_DEVICES=2 $B --list-ops 2>/dev/null | grep -E "^ *[A-Z_0-9]+$" | tr -d " "; } > $O/list
one() { op=$1; i=$(( ($2-1) % 4 )); g=(2 6 12 14); [ -e ~/v2/ABORT ] && return
  if [ $op = MUL_MAT_nonvfp4 ]; then a=(-o MUL_MAT -p '^(?!.*nvfp4)'); else a=(-o $op); fi
  CUDA_VISIBLE_DEVICES=${g[$i]} timeout 1800 $B test -b CUDA0 "${a[@]}" 2>&1 | sed 's/\x1b\[[0-9;]*m//g' > $O/$op.txt; rc=${PIPESTATUS[0]}
  echo "$op rc=$rc ok=$(grep -c 'OK$' $O/$op.txt) fail=$(grep -c 'FAIL$' $O/$op.txt)" >> $O/sum.txt; }
export -f one; export B O; rm -f $O/sum.txt
xargs -P 4 --process-slot-var=SLOT -I{} bash -c 'one {} $((SLOT+1))' < $O/list
echo CHK_DONE >> $O/sum.txt
