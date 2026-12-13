#!/bin/bash
# Runs on t120h-m10. Standard correctness + perf suite for one build.
# Usage: remote_bench.sh <out_dir> [quick]
set -u

OUT=$1
MODE=${2:-full}
cd ~/llama.cpp-m10
mkdir -p "$OUT"

GPU1=2            # single-GPU runs (GPU0 runs hot)
GPU4=4,5,6,7      # 4-GPU runs
TBO=./build/bin/test-backend-ops
BENCH=./build/bin/llama-bench

nvidia-smi dmon -s pucm -d 2 > "$OUT/dmon.log" 2>&1 &
DMON=$!

# abort if any GPU goes over 90 C
(
    while sleep 3; do
        hot=$(nvidia-smi --query-gpu=index,temperature.gpu --format=csv,noheader,nounits | awk -F', ' '$2>90{print $1":"$2}')
        if [ -n "$hot" ]; then
            echo "ABORT hot GPU: $hot" >> "$OUT/ABORTED"
            pkill -f "[b]uild/bin/llama-bench"; pkill -f "[b]uild/bin/test-backend-ops"
        fi
    done
) &
WATCH=$!

cleanup() { kill $DMON $WATCH 2>/dev/null; }
trap cleanup EXIT

export CUDA_VISIBLE_DEVICES=$GPU1

# correctness
fail=0
for op in MUL_MAT MUL_MAT_ID FLASH_ATTN_EXT GET_ROWS; do
    filt=""
    [ $op = MUL_MAT ] && filt='^type_a=(?!nvfp4).*per=\[0,1,2,3\],k_v=0'
    [ $op = FLASH_ATTN_EXT ] && filt='^hsk=(64|128|256),'
    if [ -n "$filt" ]; then
        $TBO test -b CUDA0 -o $op -p "$filt" -j 8 > "$OUT/test_$op.log" 2>&1
    else
        $TBO test -b CUDA0 -o $op -j 8 > "$OUT/test_$op.log" 2>&1
    fi
    rc=$?
    if [ $rc -ne 0 ] || grep -q FAIL "$OUT/test_$op.log"; then
        echo "$op rc=$rc" >> "$OUT/TEST_FAILED"
        fail=1
    fi
done
[ -f "$OUT/ABORTED" ] && exit 3
[ $fail -ne 0 ] && echo "correctness failed, see TEST_FAILED" && exit 2

# op perf
$TBO perf -b CUDA0 -o MUL_MAT -p 'type_a=(q4_0|q4_K|q8_0|q6_K|q5_K|f16|mxfp4|iq4_xs),' > "$OUT/perf_MUL_MAT.log" 2>&1
$TBO perf -b CUDA0 -o MUL_MAT_ID > "$OUT/perf_MUL_MAT_ID.log" 2>&1
$TBO perf -b CUDA0 -o FLASH_ATTN_EXT -p '^hsk=(128|256),.*,kv=(4096|16384),nb=(1|4|512),' > "$OUT/perf_FLASH_ATTN_EXT.log" 2>&1
[ -f "$OUT/ABORTED" ] && exit 3
[ "$MODE" = quick ] && exit 0

# llama-bench, 1 GPU
for m in \
    ~/.cache/llama.cpp/TheBloke_TinyLlama-1.1B-Chat-v1.0-GGUF_tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf \
    ~/models/bench/Qwen_Qwen3-8B-Q4_0.gguf \
    ~/models/bench/Qwen3-8B-Q4_K_M.gguf \
    ~/models/bench/Qwen3-4B-Q8_0.gguf; do
    [ -f "$m" ] || continue
    # skip files that are still downloading
    pgrep -f "[c]url.*$(basename "$m")" >/dev/null && continue
    $BENCH -m "$m" -ngl 99 -fa 1 -p 512 -n 128 -r 3 -o json > "$OUT/bench1_$(basename "$m" .gguf).json" 2> "$OUT/bench1_$(basename "$m" .gguf).err"
    [ -f "$OUT/ABORTED" ] && exit 3
done

# llama-bench, 4 GPU MoE
export CUDA_VISIBLE_DEVICES=$GPU4
m=~/models/bench/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf
$BENCH -m "$m" -ngl 99 -fa 1 -p 512 -n 128 -r 3 -o json > "$OUT/bench4_$(basename "$m" .gguf).json" 2> "$OUT/bench4_$(basename "$m" .gguf).err"
[ -f "$OUT/ABORTED" ] && exit 3
exit 0
