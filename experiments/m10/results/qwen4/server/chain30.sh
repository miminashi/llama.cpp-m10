# prompt speed and first generation at 32k, before and after the row list change
cd ~/q4/g; while pgrep -f "^bash chain28.sh" > /dev/null; do sleep 2; done
export M=$HOME/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf DEPTHS=32 KINDS=code
( sleep 1; exec bash gpumon.sh gm30.txt ) &
O=$HOME/q4/bins/idx/build-nccl
rm -rf b30; bash ~/ru/bench.sh b30 2 "old=$O,LD_LIBRARY_PATH=$O/bin,NCCL_PROTO=Simple;-ub 1024" "new=$HOME/llama.cpp-m10-q4/build-nccl,NCCL_PROTO=Simple;-ub 1024"
cat b30/progress.txt; echo CHAIN_DONE
