#!/bin/bash
# Runs on t120h-m10. Paired llama-bench A/B: every GPU runs both builds, so per-GPU offsets cancel in the ratio.
# Half of the GPUs run A then B, the other half B then A, to balance drift (heat) over time.
# Usage: remote_ab.sh <out_dir> <dir_A> <dir_B>
# Env: AB_ARGS (llama-bench args, default "-p 512 -n 128"), AB_SKIP4=1 skips the 4-GPU model
set -u

OUT=$1
DA=$2
DB=$3
mkdir -p "$OUT"
ARGS=${AB_ARGS:--p 512 -n 128}

GPUS1="2 6 10 14"              # single-GPU runs, one per board (3 per board went over 90 C)
GROUPS4="4,5,6,7 12,13,14,15"  # 4-GPU runs
MODELS1="$HOME/.cache/llama.cpp/TheBloke_TinyLlama-1.1B-Chat-v1.0-GGUF_tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf
$HOME/models/bench/Qwen_Qwen3-8B-Q4_0.gguf
$HOME/models/bench/Qwen3-8B-Q4_K_M.gguf
$HOME/models/bench/Qwen3-4B-Q8_0.gguf"
MODEL4=$HOME/models/bench/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf

nvidia-smi dmon -s pucm -d 5 > "$OUT/dmon.log" 2>&1 &
DMON=$!
(
    while sleep 3; do
        hot=$(nvidia-smi --query-gpu=index,temperature.gpu --format=csv,noheader,nounits | awk -F', ' '$2>90{print $1":"$2}')
        if [ -n "$hot" ]; then
            echo "ABORT hot GPU: $hot" >> "$OUT/ABORTED"
            pkill -f "[b]uild/bin/llama-bench"
        fi
    done
) &
WATCH=$!
cleanup() { kill $DMON $WATCH 2>/dev/null; }
trap cleanup EXIT

# run_one <gpus> <tag> <order> <models...>
run_one() {
    local gpus=$1 tag=$2 order=$3; shift 3
    local d v m
    for v in $order; do
        [ $v = A ] && d=$DA || d=$DB
        for m in "$@"; do
            [ -f "$m" ] || continue
            [ -f "$OUT/ABORTED" ] && return
            CUDA_VISIBLE_DEVICES=$gpus "$d/build/bin/llama-bench" -m "$m" -ngl 99 -fa 1 $ARGS -r 3 -o json \
                > "$OUT/${tag}_${v}_$(basename "$m" .gguf).json" 2> "$OUT/${tag}_${v}_$(basename "$m" .gguf).err"
        done
    done
}

i=0
for g in $GPUS1; do
    [ $((i % 2)) -eq 0 ] && order="A B" || order="B A"
    run_one $g "g$g" "$order" $MODELS1 &
    i=$((i + 1))
done
wait $(jobs -p | grep -v -e "^$DMON$" -e "^$WATCH$")

[ "${AB_SKIP4:-0}" = 1 ] && GROUPS4=""
i=0
for g in $GROUPS4; do
    [ $((i % 2)) -eq 0 ] && order="A B" || order="B A"
    run_one $g "q${g//,/}" "$order" $MODEL4 &
    i=$((i + 1))
done
wait $(jobs -p | grep -v -e "^$DMON$" -e "^$WATCH$")

[ -f "$OUT/ABORTED" ] && exit 3
exit 0
