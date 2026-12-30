#!/bin/bash
# ops.sh BUILD_BIN_DIR OUT GPU... ; every op of test-backend-ops, one process per op, shared out over the GPUs; stops above 88 C
B=$1; O=$2; shift 2; mkdir -p $O; rm -f $O/sum.txt; export B O GP="$*" LD_LIBRARY_PATH=$B
CUDA_VISIBLE_DEVICES=$1 $B/test-backend-ops --list-ops 2>/dev/null | grep -E "^ *[A-Z_0-9]+$" | tr -d " " > $O/ops.lst
xargs -a $O/ops.lst -P $# --process-slot-var=S -I{} bash -c 'g=($GP); g=${g[$S]}; while [ $(nvidia-smi -i $g --query-gpu=temperature.gpu --format=csv,noheader) -gt 80 ]; do sleep 5; done
  CUDA_VISIBLE_DEVICES=$g timeout 3600 $B/test-backend-ops test -b CUDA0 -o {} > $O/{}.txt 2>&1; echo "{} rc=$? ok=$(grep -c "OK.\[0m$\|OK$" $O/{}.txt) fail=$(grep -c "FAIL" $O/{}.txt)" >> $O/sum.txt'
echo "$O ops $(wc -l < $O/sum.txt)/$(wc -l < $O/ops.lst) ok $(sed 's/.*ok=//;s/ .*//' $O/sum.txt | paste -sd+ | bc) fail $(sed 's/.*fail=//' $O/sum.txt | paste -sd+ | bc) rc!=0: $(grep -v 'rc=0' $O/sum.txt | paste -sd';')"
