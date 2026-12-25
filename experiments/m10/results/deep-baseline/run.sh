#!/bin/bash
# pp512 / tg128 at depth 0, 32k, 64k with the final build, N=8 tensor; starts after base0_nccl.sh
set -u
until grep -q B0N_DONE ~/b0n/progress.txt || ! pgrep -f "[b]ase0_nccl.sh" >/dev/null; do sleep 5; done
G=0,1,2,3,4,5,6,7
OUT=~/deep; mkdir -p $OUT
export GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1 NCCL_PROTO=LL NCCL_DEBUG=ERROR CUDA_VISIBLE_DEVICES=$G
for r in 1 2; do for d in 0 32768 65536; do
  [ -e ~/v2/ABORT ] && exit 3
  while [ "$(nvidia-smi -i $G --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1)" -gt 65 ]; do sleep 5; done
  ~/llama.cpp-m10-rmv/build-nccl/bin/llama-bench -m ~/models/bench/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf -sm tensor -fa 1 -ngl 99 -p 512 -n 128 -d $d -r 2 -o jsonl > $OUT/d${d}_r$r.jsonl 2> $OUT/d${d}_r$r.err
  echo "d=$d r=$r rc=$? $(nvidia-smi -i $G --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1)C" >> $OUT/progress.txt
done; done
echo DEEP_DONE >> $OUT/progress.txt
