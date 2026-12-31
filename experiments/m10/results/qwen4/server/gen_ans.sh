# neutral answers for the fixed-text draft test: baseline build, layer split, two GPU groups at the same time
cd ~/q4/g; mkdir -p fa; M=~/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
W() { # gpus port texts...
  local g=$1 port=$2 h=0 t; shift 2
  CUDA_VISIBLE_DEVICES=$g ~/llama.cpp-m10-ru/build-nccl/bin/llama-server -m $M -ngl 99 -sm layer -fa on -c 90112 -np 1 --port $port -b 2048 -ub 512 --spec-type draft-mtp --spec-draft-n-max 2 > fa/server_$port.log 2>&1 & local P=$!
  for i in $(seq 200); do curl -s localhost:$port/health | grep -q ok && break; sleep 1; done
  ( for x in "$@"; do python3 -I gen_ans.py $port ~/ru/prompts/$x.txt fa/$x.tok > fa/$x.gen 2>&1; echo "$x rc=$? tokens $(wc -l < fa/$x.tok) $(date +%T)"; done ) & local Q=$!
  while kill -0 $Q 2>/dev/null; do t=$(nvidia-smi -i $g --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1); [ $t -gt $h ] && h=$t; [ $t -gt 88 ] && { echo TOO_HOT; kill $P $Q; }; sleep 3; done
  kill $P; wait $P 2>/dev/null; echo "group $port max ${h}C"; }
W 0,2,3,4,6,12,13,14 8097 ${1:-code_32 prose_64} &
W 1,5,7,8,10,11 8098 ${2:-prose_32 code_64} &
wait
echo CHAIN_DONE
