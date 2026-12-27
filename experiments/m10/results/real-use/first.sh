#!/bin/bash
# prompts, short profile of one MTP round, then one round of the baseline with temperatures logged per GPU
cd ~/ru; export CUDA_VISIBLE_DEVICES=0,2,3,4,6,12,13,14
nvidia-smi --query-gpu=timestamp,index,temperature.gpu,clocks.sm,power.draw --format=csv,noheader,nounits -l 5 > ~/ru/temp.csv & T=$!
mkdir -p src; [ -s prompts/prose_64.txt ] || {
GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1 ~/llama.cpp-m10-pp/build-nccl/bin/llama-server -m ~/models/bench/Qwen3.6-35B-A3B-MTP-UD-Q4_K_XL.gguf -ngl 99 -sm tensor -c 4096 -np 1 --port 8099 --no-warmup > mkp.log 2>&1 & P=$!
for i in $(seq 100); do curl -s localhost:8099/health | grep -q ok && break; sleep 2; done
python3 -I mkprompt.py ~/llama.cpp-m10-pp ~/data/wikitext-2-raw/wiki.test.raw prompts 8099 > prompts.txt 2>&1; kill $P; wait $P; }
MTP_PROF=2 DEPTHS=0 T0=60 bash bench.sh prof 1 prof=$HOME/llama.cpp-m10-ru/build-nccl
bash bench.sh base 1 "base=$HOME/llama.cpp-m10-pp/build-nccl"
kill $T; echo FIRST_DONE >> base/progress.txt
