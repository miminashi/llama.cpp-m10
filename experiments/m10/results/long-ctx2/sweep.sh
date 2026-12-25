#!/bin/bash
# usage: sweep.sh BUILD GPU OUT ; pp attention kernel shapes (GGML_CUDA_FA_PP, 0 = tile kernel): op tests, then op perf
set -u
B=$1; export CUDA_VISIBLE_DEVICES=$2; O=$3; mkdir -p $O
T='FLASH_ATTN_EXT'; TP='hsk=256,hsv=256,nh=[12],nr23=\[[128],[12]\].*type_K=f16'; PP='hsk=256,hsv=256,nh=1,nr23=\[2,1\],kv=[0-9]*,nb=512'
cool() { while [ "$(nvidia-smi -i $CUDA_VISIBLE_DEVICES --query-gpu=temperature.gpu --format=csv,noheader)" -gt ${T0:-50} ]; do sleep 3; done; }
for s in 1 2 3 4 5 6; do
  [ -e ~/v2/ABORT ] && { echo ABORT; exit 3; }
  GGML_CUDA_FA_PP=$s $B/bin/test-backend-ops test -b CUDA0 -o $T -p "$TP" 2>&1 | sed 's/\x1b\[[0-9;]*m//g' > $O/test_$s.txt
  echo "shape $s: OK $(grep -c 'OK$' $O/test_$s.txt) FAIL $(grep -c 'FAIL$' $O/test_$s.txt)"
done
for r in 1 2 3; do for s in 0 1 2 3 4 5 6; do
  [ -e ~/v2/ABORT ] && { echo ABORT; exit 3; }
  cool
  GGML_CUDA_FA_PP=$s $B/bin/test-backend-ops perf -b CUDA0 -o $T -p "$PP" 2>&1 | sed 's/\x1b\[[0-9;]*m//g' > $O/perf_${s}_r$r.txt
  echo "r$r shape $s: $(grep -o '[0-9.]* us/run' $O/perf_${s}_r$r.txt | tr '\n' ' ')"
done; done
