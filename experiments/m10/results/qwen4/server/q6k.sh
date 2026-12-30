# the q6_K MUL_MAT cases behind the abort: padded src1 rows one process per n, permuted/broadcast ones one process each, then everything else
cd ~/q4/g; rm -rf q6_base q6_new; mkdir -p q6_base q6_new
one() { n=${1%%@*}; r=${1#*@}; i=${r%%@*}; p=${r#*@}; b=$HOME/llama.cpp-m10-q4; g=10; [ $n = base ] && { b=$HOME/llama.cpp-m10-ru; g=11; }
  CUDA_VISIBLE_DEVICES=$g timeout 900 $b/build-nccl/bin/test-backend-ops test -b CUDA0 -o MUL_MAT -p "$p" > q6_$n/$i.txt 2>&1; echo "$i $n rc=$? ok=$(grep -aE '^ *MUL_MAT\(' q6_$n/$i.txt | grep -ac OK) fail=$(grep -aE '^ *MUL_MAT\(' q6_$n/$i.txt | grep -ac FAIL) $(grep -ao 'GGML_ASSERT.*' q6_$n/$i.txt | head -1)"; }
export -f one
for n in new base; do
  for c in 2 3 5 8 9 13 16; do echo "$n@kv$c@^type_a=q6_K,.*,n=$c,.*k_v=1280"; done
  echo "$n@perm@^type_a=q6_K,.*per=(?!\[0,1,2,3\])"; echo "$n@bc@^type_a=q6_K,.*bs=\[3,2\],nr=\[2,2\]"; echo "$n@wt@^type_a=q6_K,.*weights=1"
  echo "$n@rest@^type_a=q6_K,(?!.*nvfp4)(?!.*k_v=1280)(?!.*nr=\[2,2\])(?!.*weights=1).*per=\[0,1,2,3\]"
done | xargs -P 4 -d '\n' -I{} bash -c 'one "$1"' _ {} 2>/dev/null | sort
