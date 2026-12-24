#!/bin/bash
# test-backend-ops on GPU 12 for the touched ops: A (m10-opt, lr) and B (router-mv, rmv)
OUT=$HOME/rmv/tbo; mkdir -p $OUT
for b in A B; do
  case $b in A) d=$HOME/llama.cpp-m10-lr/build-nccl/bin;; B) d=$HOME/llama.cpp-m10-rmv/build-nccl/bin;; esac
  for o in MUL_MAT MUL_MAT_SAME_INPUT MUL_MAT_FUSION; do
    CUDA_VISIBLE_DEVICES=12 LD_LIBRARY_PATH=$d timeout 2400 $d/test-backend-ops -b CUDA0 -o $o > $OUT/${b}_$o.txt 2>&1
    echo "$b $o exit $? ok $(grep -c 'OK' $OUT/${b}_$o.txt) fail $(grep -c 'FAIL' $OUT/${b}_$o.txt)" >> $OUT/summary.txt
  done
done
echo TBO_DONE >> $OUT/summary.txt
