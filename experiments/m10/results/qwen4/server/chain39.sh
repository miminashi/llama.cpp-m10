# MTP draft accuracy on a fixed text after a 32k prompt, 2 builds x 2 ubatch sizes x 2 texts
cd ~/q4/g; G=0,2,3,4,6,12,13,14; mkdir -p fo
export GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1 LLAMA_SPLIT_ATTN_REPLICAS=1 LLAMA_SPLIT_EXPERT_REPLICAS=1 NCCL_PROTO=Simple NCCL_DEBUG=ERROR CUDA_VISIBLE_DEVICES=$G
T() { nvidia-smi -i $G --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1; }
for n in base new; do b=$HOME/llama.cpp-m10-q4; [ $n = base ] && b=$HOME/llama.cpp-m10-ru
  g++ -O2 -std=c++17 -I$b/common -I$b/include -I$b/ggml/include -I$b/vendor forced.cpp -o fo/forced_$n -L$b/build-nccl/bin -lllama-common -lllama -lggml -lggml-base -Wl,-rpath,$b/build-nccl/bin || { echo BUILD_FAILED; echo CHAIN_DONE; exit 1; }
done
for k in code prose; do for c in base:512 new:1024 base:1024 new:512; do n=${c%:*}; u=${c#*:}; o=fo/${k}_${n}_$u
  [ -f $o.txt ] && [ $(wc -l < $o.txt) = 4000 ] && continue # a finished run is kept, so the chain can resume
  while [ $(T) -gt 50 ]; do sleep 2; done
  PREFIX=${PREFIX:-32000} STEPS=${STEPS:-4000} OUT=$o.txt fo/forced_$n -m ~/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf -ngl 99 -sm tensor -fa on -c 131072 -b 2048 -ub $u --spec-type draft-mtp --spec-draft-n-max 2 -f ~/ru/prompts/${k}_64.txt > $o.log 2>&1 & p=$!
  h=0; while kill -0 $p 2>/dev/null; do t=$(T); [ $t -gt $h ] && h=$t; [ $t -gt 88 ] && kill $p; sleep 2; done; wait $p; echo "$o rc=$? max ${h}C lines $(wc -l < $o.txt)"
done; done
python3 -I forced_cmp.py fo
echo CHAIN_DONE
