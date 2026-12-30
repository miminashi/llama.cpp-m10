# the op tests that ops.sh and chain36.sh leave out: fused graphs (not in --list-ops), the other MUL_MAT types; then a prompt that nearly fills the 128k context
cd ~/q4/g; Q=$HOME/llama.cpp-m10-q4; R=$HOME/llama.cpp-m10-ru
while pgrep -f "^bash chain3[56].sh" > /dev/null; do sleep 5; done
rm -rf fu_new fu_base; mkdir -p fu_new fu_base; export Q R
one() { n=${1%%:*}; t=${1#*:}; g=(0 1 2 3 4 5 6 7 8 10 11 12 13 14); g=${g[$S]}; b=$Q; [ $n = base ] && b=$R; a=(-o $t); [[ $t == type_* ]] && a=(-o MUL_MAT -p "^type_a=${t#type_},")
  while [ $(nvidia-smi -i $g --query-gpu=temperature.gpu --format=csv,noheader) -gt 80 ]; do sleep 3; done
  CUDA_VISIBLE_DEVICES=$g LD_LIBRARY_PATH=$b/build-nccl/bin timeout 1800 $b/build-nccl/bin/test-backend-ops test -b CUDA0 "${a[@]}" > fu_$n/$t.txt 2>&1; }
export -f one
{ grep -oE 'return "[A-Z][A-Z0-9_]+";' $Q/tests/test-backend-ops.cpp | cut -d'"' -f2 | sort -u | grep -vxFf opn/ops.lst; printf 'type_%s\n' q1_0 q2_0 iq3_xxs f8_e4m3 nvfp4; } > fu.lst
sed 's/.*/new:&\nbase:&/' fu.lst | xargs -P 14 --process-slot-var=S -I{} bash -c 'one {}'
mkdir -p mmc_base mmc_new; for f in mm36/*_*.txt; do n=$(basename $f .txt); cp $f mmc_${n%%_*}/${n#*_}.txt; done
python3 -I opcount.py opb opn; python3 -I opcount.py mmc_base mmc_new; python3 -I opcount.py fu_base fu_new
mkdir -p p128; cat ~/ru/prompts/code_64.txt ~/ru/prompts/prose_64.txt > p128/code_128.txt
export M=$HOME/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
rm -rf f37; PROMPTS=$PWD/p128 DEPTHS=128 KINDS=code bash ~/ru/bench.sh $PWD/f37 1 "new=$Q/build-nccl,NCCL_PROTO=Simple;-ub 1024"; cat f37/progress.txt
echo CHAIN_DONE
