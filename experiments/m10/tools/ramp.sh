#!/bin/bash
# ramp.sh <model> <out_dir> <gpu-count...>: -sm tensor llama-bench with growing GPU counts, stop above LIMIT watts (iLO)
M=$1; OUT=$2; shift 2; LIMIT=${LIMIT:-750}
P=/tmp/claude-1000/s/571081102549/scratchpad/ilo_power.sh
mkdir -p $OUT
for N in "$@"; do
  G=$(seq -s, 0 $((N-1)))
  echo "== N=$N GPUs=$G" | tee -a $OUT/log.txt
  ssh t120h-m10 "cd ~/llama.cpp-m10 && CUDA_VISIBLE_DEVICES=$G GGML_CUDA_ALLREDUCE=${AR:-none} NCCL_DEBUG=${NCCL_DEBUG:-WARN} timeout 1500 ./${BIN:-build}/bin/llama-bench -m ~/models/bench/$M.gguf -ngl 99 -fa 1 -sm ${SM:-tensor} -p 512 -n 128 -r 2 -o md 2>&1" > $OUT/bench_$N.txt &
  SP=$!; MAX=0; TMAX=0; ABORT=0
  while kill -0 $SP 2>/dev/null; do
    W=$($P 2>/dev/null); [[ "$W" =~ ^[0-9]+$ ]] || W=0
    (( W > MAX )) && MAX=$W
    T=$(ssh t120h-m10 "nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1"); [[ "$T" =~ ^[0-9]+$ ]] || T=0
    (( T > TMAX )) && TMAX=$T
    if (( T > 90 )); then ssh t120h-m10 'pkill -f "[l]lama-bench -m "'; ABORT=1; echo "ABORT at ${T}C" | tee -a $OUT/log.txt; fi
    if (( W > LIMIT )); then ssh t120h-m10 'pkill -f "[l]lama-bench -m "'; ABORT=1; echo "ABORT at $W W" | tee -a $OUT/log.txt; fi
    sleep 3
  done
  wait $SP
  echo "N=$N max_power=$MAX W max_temp=${TMAX}C" | tee -a $OUT/log.txt
  grep -E "^\| [a-z]" $OUT/bench_$N.txt | tail -2 | tee -a $OUT/log.txt
  (( ABORT )) && exit 2
  (( MAX > LIMIT - 60 )) && { echo "near limit, stop ramp" | tee -a $OUT/log.txt; exit 3; }
done
