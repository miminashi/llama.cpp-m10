#!/bin/bash
# catch.sh BUILD MAXSTARTS LIMIT ; start the server again and again, measure a short generation, and inspect the process when it is slower than LIMIT t/s
cd ~/q4/g; B=$1; export M=$HOME/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf; G=0,2,3,4,6,12,13,14
export GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1 LLAMA_SPLIT_ATTN_REPLICAS=1 LLAMA_SPLIT_EXPERT_REPLICAS=1 NCCL_PROTO=Simple NCCL_DEBUG=ERROR CUDA_VISIBLE_DEVICES=$G
req() { NP=${2:-256} timeout 60 python3 -I ~/ru/req.py ~/ru/prompts/code_0.txt /dev/null $1 | sed 's/.*gen/gen/'; }
look() { # main facts of the running process: busy threads with their CPU, clocks of those CPUs, context switches, faults, NUMA pages
  a=$(awk '{print $10,$12}' /proc/$P/stat); numa0=$(grep -E "numa_hint_faults |numa_pages_migrated" /proc/vmstat | tr '\n' ' ')
  req load 256 > /tmp/q4_look & sleep 1.5
  top -H -b -n 2 -d 2 -p $P | awk '/PID/{n++} n==2' | head -6 | cut -c1-90
  for i in 1 2 3; do t=$(ps -L -o lwp=,psr=,pcpu= -p $P | sort -k3 -rn | head -3 | awk '{print $2}'); for c in $t; do echo -n "cpu$c $(($(cat /sys/devices/system/cpu/cpu$c/cpufreq/scaling_cur_freq)/1000)) MHz; "; done; sleep 0.7; done; echo
  wait %2 2>/dev/null; sleep 5; cat /tmp/q4_look
  echo "faults min,maj before: $a after: $(awk '{print $10,$12}' /proc/$P/stat)"; echo "vmstat before $numa0"; echo "vmstat after  $(grep -E 'numa_hint_faults |numa_pages_migrated' /proc/vmstat | tr '\n' ' ')"
  awk '{for(i=1;i<=NF;i++) if($i~/^N[01]=/){split($i,q,"=");s[q[1]]+=q[2]}} END{for(k in s) print k,int(s[k]*4/1024),"MiB"}' /proc/$P/numa_maps
  nvidia-smi -i $G --query-gpu=clocks.sm,clocks.mem,pstate,pcie.link.gen.current,pcie.link.width.current,clocks_throttle_reasons.active --format=csv,noheader | sort | uniq -c
}
n_ok=0
for s in $(seq $2); do
  $B/bin/llama-server -m $M -ngl 99 -sm tensor -fa on -c 131072 -np 1 --port 8099 -ub 1024 --spec-type draft-mtp --spec-draft-n-max 2 > catch.log 2>&1 & P=$!
  for i in $(seq 90); do curl -s localhost:8099/health | grep -q ok && break; kill -0 $P 2>/dev/null || break; sleep 1; done
  v=$(req s$s); echo "start $s $v"; g=$(echo $v | awk '{print $3}')
  if awk "BEGIN{exit !($g < $3)}"; then echo "== SLOW"; look; kill $P; wait $P 2>/dev/null; [ $n_ok -gt 0 ] && break
  elif [ $n_ok = 0 ]; then n_ok=1; echo "== FAST"; look; kill $P; wait $P 2>/dev/null
  else kill $P; wait $P 2>/dev/null; fi
done
echo CATCH_DONE
