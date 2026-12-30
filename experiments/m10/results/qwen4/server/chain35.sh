# final measurement: 3 alternating rounds against the baseline, then the acceptance, Qwen3.6 and the 128k start
cd ~/q4/g; Q=$HOME/llama.cpp-m10-q4; R=$HOME/llama.cpp-m10-ru
while pgrep -f "^bash chain34.sh" > /dev/null; do sleep 2; done
python3 -I - <<'P' || { echo GATE_FAILED; echo CHAIN_DONE; exit 1; }
import re
t=open('chain34.out').read(); k=[float(x) for x in re.findall(r'Mean KLD: *([0-9.]+)',t)]; f=dict(re.findall(r'(op[nb]) ops .* fail (\d+)',t)); print('KLD',k,'fail',f)
assert len(k)==4 and max(k[0],k[2])<=0.0201 and max(k[1],k[3])<=0.01307 and int(f['opn'])<=int(f['opb'])
P
(exec setsid python3 -I fastmon.py fm35.txt > /dev/null 2>&1 < /dev/null) &
export M=$HOME/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
rm -rf f35; bash ~/ru/bench.sh f35 3 "base=$R/build-nccl,NCCL_PROTO=Simple;-ub 512" "new=$Q/build-nccl,NCCL_PROTO=Simple;-ub 1024"; cat f35/progress.txt
M=$HOME/models/bench/Qwen3.6-35B-A3B-MTP-UD-Q4_K_XL.gguf R=3 DEPTHS=0 N=128 bash lb.sh l35 "base=$R" "new=$Q"
rm -rf a35; for d in 0 32 64; do bash acc4.sh a35 $d; done
echo CHAIN_DONE
