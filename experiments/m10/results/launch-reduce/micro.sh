#!/bin/bash
# nvprof kernel times of the same-input and gate/up/GLU test cases on GPU 12; $1 = tag, extra env passed through
B=${B:-$HOME/llama.cpp-m10-lr/build-nccl/bin}
OUT=$HOME/lr/micro; mkdir -p $OUT
P="/usr/local/cuda-12.8/bin/nvprof --print-gpu-trace --csv --normalized-time-unit us"
CUDA_VISIBLE_DEVICES=12 $P --log-file $OUT/$1_same.csv $B/test-backend-ops -b CUDA0 -o MUL_MAT_SAME_INPUT > /dev/null 2>&1
CUDA_VISIBLE_DEVICES=12 $P --log-file $OUT/$1_glu.csv $B/test-backend-ops -b CUDA0 -o MUL_MAT_FUSION -p "type=q8_0,glu_op=2,m=1,n=(64|101),k=2048" > /dev/null 2>&1
for f in same glu; do
  echo "== $1 $f"
  python3 -I - $OUT/$1_$f.csv <<'PY'
import csv, re, sys
L = [l for l in open(sys.argv[1]) if not l.startswith("==")]
r = csv.reader(L); h = next(r); next(r)
for x in r:
    n = x[h.index("Name")]
    if "CUDA" in n or "concat" in n.lower() or "bin_bcast" in n or "q4_K" in n:
        continue
    print(x[h.index("Duration")], x[h.index("Grid X")], x[h.index("Registers Per Thread")], re.sub(r"\(.*", "", n)[:60])
PY
done
