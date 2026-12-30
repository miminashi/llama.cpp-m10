# MUL_MAT per weight type, new and base: one process per type, so an abort only hides the rest of its own type
cd ~/q4/g; Q=$HOME/llama.cpp-m10-q4; R=$HOME/llama.cpp-m10-ru
while pgrep -f "^bash chain35.sh" > /dev/null; do sleep 5; done
rm -rf mm36; mkdir -p mm36; export Q R
one() { n=${1%%:*}; t=${1#*:}; g=(0 1 2 3 4 5 6 7 8 10 11 12 13 14); g=${g[$S]}; b=$Q; [ $n = base ] && b=$R; o=mm36/${n}_$t.txt
  CUDA_VISIBLE_DEVICES=$g LD_LIBRARY_PATH=$b/build-nccl/bin timeout 1800 $b/build-nccl/bin/test-backend-ops test -b CUDA0 -o MUL_MAT -p "^type_a=$t,(?!.*nvfp4)" > $o 2>&1
  echo "$t $n rc=$? ok=$(grep -c "OK" $o) fail=$(grep -c "FAIL" $o)" >> mm36/sum.txt; }
export -f one
for t in f32 f16 bf16 q8_0 q4_0 q4_1 q4_K q5_0 q5_1 q5_K q6_K q2_K q3_K iq4_nl iq4_xs iq3_xs iq3_s iq2_xxs iq2_xs iq2_s iq1_s iq1_m mxfp4 tq1_0 tq2_0; do echo new:$t; echo base:$t; done | xargs -P 14 --process-slot-var=S -I{} bash -c 'one {}'
sort mm36/sum.txt | paste - - ; awk '{split($4,a,"=");split($5,b,"=");o[$2]+=a[2];f[$2]+=b[2]}END{for(n in o)print n,"ok",o[n],"fail",f[n]}' mm36/sum.txt
echo CHAIN_DONE
