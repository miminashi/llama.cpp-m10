#!/bin/bash
# test-backend-ops on GPU 12 for the touched ops: A (m10-opt, shx) and F (launch-reduce, lr)
OUT=$HOME/lr/tbo_final; mkdir -p $OUT
for b in A F; do
  case $b in A) d=$HOME/llama.cpp-m10-shx/build-nccl/bin;; F) d=$HOME/llama.cpp-m10-lr/build-nccl/bin;; esac
  for o in MUL_MAT_ID MUL_MAT_FUSION MUL_MAT_SAME_INPUT MUL_MAT; do
    f=""; [ $o = MUL_MAT ] && f="type_a=(q8_0|f32)"
    CUDA_VISIBLE_DEVICES=12 LD_LIBRARY_PATH=$d timeout 2400 $d/test-backend-ops -b CUDA0 -o $o ${f:+-p $f} > $OUT/${b}_$o.txt 2>&1
    echo "$b $o exit $? ok $(grep -c 'OK' $OUT/${b}_$o.txt) fail $(grep -c 'FAIL' $OUT/${b}_$o.txt)" >> $OUT/summary.txt
  done
done
echo TBO_DONE >> $OUT/summary.txt
