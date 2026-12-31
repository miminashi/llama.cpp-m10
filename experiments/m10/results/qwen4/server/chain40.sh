# is the low accuracy of the target a tool error? same 1000 positions with 32k / 2k of context, tensor / layer split, baseline build
cd ~/q4/g; mkdir -p fp; b=$HOME/llama.cpp-m10-ru
export GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1 LLAMA_SPLIT_ATTN_REPLICAS=1 LLAMA_SPLIT_EXPERT_REPLICAS=1 NCCL_PROTO=Simple NCCL_DEBUG=ERROR
g++ -O2 -std=c++17 -I$b/common -I$b/include -I$b/ggml/include -I$b/vendor forced.cpp -o fp/forced -L$b/build-nccl/bin -lllama-common -lllama -lggml -lggml-base -Wl,-rpath,$b/build-nccl/bin || { echo BUILD_FAILED; echo CHAIN_DONE; exit 1; }
R() { # name gpus split skip prefix
  CUDA_VISIBLE_DEVICES=$2 SKIP=$4 PREFIX=$5 STEPS=1000 OUT=fp/$1.txt fp/forced -m ~/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf -ngl 99 -sm $3 -fa on -c 40960 -b 2048 -ub 512 --spec-type draft-mtp --spec-draft-n-max 2 -f ~/ru/prompts/${T:-code}_64.txt > fp/$1.log 2>&1 & local p=$! h=0 t
  while kill -0 $p 2>/dev/null; do t=$(nvidia-smi -i $2 --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1); [ $t -gt $h ] && h=$t; [ $t -gt 88 ] && kill $p; sleep 2; done
  wait $p; echo "$1 rc=$? max ${h}C lines $(wc -l < fp/$1.txt) $(date +%T)"; }
A=0,2,3,4,6,12,13,14; B=1,5,7,8,10,11
( R tensor_2k $A tensor 30000 2000; R tensor_32k $A tensor 0 32000 ) &
( R layer_2k $B layer 30000 2000; R layer_32k $B layer 0 32000 ) &
wait
echo CHAIN_DONE
