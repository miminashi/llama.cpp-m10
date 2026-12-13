#!/bin/bash
# Runs on t120h-m10. Sweep MMVQ nwarps / rows_per_block for ncols_dst=1 (GENERIC table).
# Usage: sweep_mmvq.sh <out_dir> "<nw>:<rpb> ..."   (rpb 0 = same as nwarps)
set -u
OUT=$1
COMBOS=$2
cd ~/llama.cpp-m10
mkdir -p "$OUT"
export PATH=/usr/local/cuda-12.8/bin:$PATH
[ -d build-sweep ] || cmake -B build-sweep -DGGML_NATIVE=ON -DGGML_CUDA=ON -DGGML_CUDA_FA_ALL_QUANTS=ON -DCMAKE_CUDA_ARCHITECTURES=50 -DLLAMA_BUILD_TESTS=ON > "$OUT/cmake.log" 2>&1
for c in $COMBOS; do
    nw=${c%:*}; rpb=${c#*:}
    printf '#define GGML_CUDA_M10_SWEEP_NW1 %s\n#define GGML_CUDA_M10_SWEEP_RPB1 %s\n' $nw $rpb > ggml/src/ggml-cuda/m10_sweep.h
    cmake --build build-sweep -j 32 --target test-backend-ops > "$OUT/build_$nw-$rpb.log" 2>&1 || { echo "build failed $c"; continue; }
    CUDA_VISIBLE_DEVICES=2 ./build-sweep/bin/test-backend-ops perf -b CUDA0 -o MUL_MAT -p 'type_a=(q4_0|q4_K|q8_0|q6_K|q5_K|mxfp4|iq4_xs|q2_K|q3_K),type_b=f32,m=4096,n=1,k=14336' > "$OUT/perf_$nw-$rpb.log" 2>&1
    echo "== nw=$nw rpb=$rpb"
    grep -E "us/run" "$OUT/perf_$nw-$rpb.log" | sed -E 's/MUL_MAT\(type_a=([a-z0-9_]+),.*runs - +([0-9.]+) us\/run.*/\1 \2/'
done
rm -f ggml/src/ggml-cuda/m10_sweep.h
