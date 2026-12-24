#!/bin/bash
# decode-path perplexity (ubatch 1), wikitext-2 test, 10 chunks of 512
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1 NCCL_PROTO=LL NCCL_DEBUG=ERROR
cd ~/lcd
for x in ${ORDER:-A B}; do
  [ -e ~/v2/ABORT ] && { echo ABORTED; exit 1; }
  if [ $x = A ]; then B=~/llama.cpp-m10-mvgn/build-nccl/bin; else B=~/llama.cpp-m10-lcd/build-nccl/bin; fi
  ~/lcd/cool.sh 0,1,2,3,4,5,6,7
  $B/llama-perplexity -m ~/models/bench/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf -sm tensor -fa 1 -ngl 99 -c 512 -b 512 -ub ${UB:-1} --chunks 10 $EXTRA -f ~/data/wikitext-2-raw/wiki.test.raw > ppl_${x}${TAG}.log 2>&1 &
  P=$!; bash ~/v2/wdpid.sh $P 0,1,2,3,4,5,6,7 & W=$!
  wait $P; kill $W 2>/dev/null
  echo "$x$TAG $(grep -a Final ppl_${x}${TAG}.log)"
done
