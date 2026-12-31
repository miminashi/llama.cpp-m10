# after the goal: where the time of the final build goes, MTP settings on Japanese text, fixed answers without a long text
cd ~/q4/g; Q=$HOME/llama.cpp-m10-q4/build-nccl; P=$HOME/ru/prompts
export M=$HOME/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
for d in 0 32 64; do bash srvprof.sh f$d $Q $P/code_$d.txt 128; python3 -I srvprof.py f$d; done
rm -rf ja43; DEPTHS=0 KINDS="essay tech chat" PROMPTS=$PWD/ja bash ~/ru/bench.sh ja43 3 "k2=$Q,NCCL_PROTO=Simple;-ub 1024" "k1=$Q,NCCL_PROTO=Simple;-ub 1024 --spec-draft-n-max 1" "off=$Q,NCCL_PROTO=Simple;-ub 1024"; cat ja43/progress.txt
bash gen_ans.sh code_0 prose_0 | grep -v CHAIN_DONE
TEXTS="code_0 prose_0" bash chain42.sh | grep -v CHAIN_DONE
python3 fr_cmp.py fr fa base_512 new_1024 code_0 prose_0
echo CHAIN_DONE
