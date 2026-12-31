# MTP draft accuracy on the same fixed answers (gen_ans.sh), baseline -ub 512 against the new build -ub 1024
cd ~/q4/g; G=0,2,3,4,6,12,13,14; mkdir -p fr
export GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1 LLAMA_SPLIT_ATTN_REPLICAS=1 LLAMA_SPLIT_EXPERT_REPLICAS=1 NCCL_PROTO=Simple NCCL_DEBUG=ERROR CUDA_VISIBLE_DEVICES=$G
T() { nvidia-smi -i $G --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1; }
for n in base new; do b=$HOME/llama.cpp-m10-q4; [ $n = base ] && b=$HOME/llama.cpp-m10-ru
  g++ -O2 -std=c++17 -I$b/common -I$b/include -I$b/ggml/include -I$b/vendor forced.cpp -o fr/forced_$n -L$b/build-nccl/bin -lllama-common -lllama -lggml -lggml-base -Wl,-rpath,$b/build-nccl/bin || { echo BUILD_FAILED; echo CHAIN_DONE; exit 1; }
done
for k in ${TEXTS:-code_32 prose_32 code_64 prose_64}; do for c in ${CONF:-base:512 new:1024}; do n=${c%:*}; u=${c#*:}; o=fr/${k}_${n}_$u
  grep -q FORCED_DONE $o.log 2>/dev/null && continue
  while [ $(T) -gt 50 ]; do sleep 2; done
  TOKENS=fa/$k.tok OUT=$o.txt fr/forced_$n -m ~/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf -ngl 99 -sm tensor -fa on -c 131072 -b 2048 -ub $u --spec-type draft-mtp --spec-draft-n-max 2 > $o.log 2>&1 & p=$!
  h=0; while kill -0 $p 2>/dev/null; do t=$(T); [ $t -gt $h ] && h=$t; [ $t -gt 88 ] && kill $p; sleep 2; done; wait $p; echo "$o rc=$? max ${h}C lines $(wc -l < $o.txt) $(date +%T)"
done; done
echo CHAIN_DONE
