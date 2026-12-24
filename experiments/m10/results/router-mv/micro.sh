#!/bin/bash
# perf of the single-vector float MUL_MAT cases on GPU ${GPU:-12}; $1 = tag, extra env (TMP_MVF, GGML_CUDA_NO_MMV_F) passed through.
# prints type, shape, us/run and the weight bytes / time in GB/s
B=${B:-$HOME/llama.cpp-m10-rmv/build-nccl/bin}
OUT=$HOME/rmv/micro; mkdir -p $OUT
CUDA_VISIBLE_DEVICES=${GPU:-12} $B/test-backend-ops perf -b CUDA0 -o MUL_MAT -p "type_a=(f32|f16|bf16),type_b=f32,m=(256|128|2048|32000),n=1,k=(2048|4096),bs=\[1,1\]" 2>&1 | grep -E "MUL_MAT\(" > $OUT/$1.txt
python3 -I - $OUT/$1.txt $1 <<'PY'
import re, sys
for l in open(sys.argv[1]):
    m = re.search(r"type_a=(\w+),.*?m=(\d+),n=1,k=(\d+).*?([\d.]+) us/run", l)
    if not m: continue
    t, M, K, us = m.group(1), int(m.group(2)), int(m.group(3)), float(m.group(4))
    b = M*K*(4 if t == "f32" else 2)
    print(f"{sys.argv[2]:6s} {t:5s} {M}x{K} {us:9.2f} us {b/us/1e3:6.1f} GB/s")
PY
