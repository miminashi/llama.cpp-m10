#!/bin/bash
# baseline build with NCCL (it does not know "flat" and falls back to "none"): llama-bench N=8 x3, then llama-server MTP K=0/2 x2 rounds
set -u
O=~/llama.cpp-m10-base0/build-nccl/bin
G=0,1,2,3,4,5,6,7
W=~/b0n; mkdir -p $W/bench
cp ~/fin/prompt_*.txt $W/
sed 's/GGML_CUDA_ALLREDUCE=flat/GGML_CUDA_ALLREDUCE=nccl/' ~/fin/run.sh > $W/run.sh
grep -q 'ALLREDUCE=nccl' $W/run.sh || exit 2
cool() { while :; do t=$(nvidia-smi -i $G --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1); [ $t -le 65 ] && break; sleep 5; done; }
for r in 1 2 3; do
  cool
  GGML_CUDA_ALLREDUCE=nccl NCCL_PROTO=LL NCCL_DEBUG=ERROR CUDA_VISIBLE_DEVICES=$G timeout 900 $O/llama-bench -m ~/models/bench/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf -sm tensor -fa 1 -ngl 99 -p 512 -n 128 -r 2 -o jsonl > $W/bench/base0_tensor8_nccl_r$r.jsonl 2> $W/bench/base0_tensor8_nccl_r$r.err
  echo "bench $r rc=$?" >> $W/progress.txt
done
B=$O G=$G M=~/models/bench/Qwen3.6-35B-A3B-MTP-UD-Q4_K_XL.gguf OUT=$W/n8_base0_nccl bash $W/run.sh
echo B0N_DONE >> $W/progress.txt
