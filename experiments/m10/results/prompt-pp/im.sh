#!/bin/bash
# im.sh : sync, build tests, moe op tests and perf on GPU 1
cd /home/ubuntu/projects/llama.cpp-m10
rsync -rlc --exclude .git --exclude .claude --exclude report --exclude experiments --exclude docs --exclude '/build*' --exclude '*.log' ./ t120h-m10:llama.cpp-m10-pp/
ssh -n t120h-m10 "export PATH=/usr/local/cuda-12.8/bin:\$PATH; cd ~/llama.cpp-m10-pp; cmake --build build-nccl -j 32 --target test-backend-ops llama-bench llama-perplexity llama-server > build.log 2>&1 || { grep -m5 error build.log; exit 1; }
[ -e ~/v2/ABORT ] && exit 3; export CUDA_VISIBLE_DEVICES=1; T=build-nccl/bin/test-backend-ops
st() { sed 's/\x1b\[[0-9;]*m//g'; }
\$T test -b CUDA0 -o MOE_FFN,MOE_FFN_RING 2>&1 | st | grep -E 'MOE_FFN' | sed 's/ne_.*//'
[ -z \"$1\" ] || { \$T test -b CUDA0 -o MUL_MAT_ID 2>&1 | st > /tmp/mmid.txt; grep -cE 'OK\$' /tmp/mmid.txt; grep -E 'FAIL\$' /tmp/mmid.txt | head; }
for e in ${2:-1}; do for r in 1 2; do GGML_CUDA_MMID_BATCH=\$e \$T perf -b CUDA0 -o MOE_FFN,MOE_FFN_RING 2>&1 | st | grep -oE 'skew=.*us/run' ; done; done; nvidia-smi -i 1 --query-gpu=temperature.gpu --format=csv,noheader"
