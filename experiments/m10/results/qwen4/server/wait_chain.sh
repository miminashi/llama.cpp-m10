# wp2.sh NAME MAXMIN : wait for the DONE line, the end of the process, or no GPU load for 5 min
idle=0
for i in $(seq $(( $2 * 4 ))); do
  r=$(ssh -o ConnectTimeout=10 t120h-m10 "tail -1 ~/q4/g/$1.out | grep -c CHAIN_DONE; pgrep -f '^bash $1.sh' | wc -l; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | awk -F', ' '\$1>5||\$2>500{n++}END{print n+0}'; pgrep -c 'cmake|cicc|cc1plus'; true" 2>/dev/null) || { sleep 15; continue; }
  set -- "$1" "$2" $r
  [ "$3" = 1 ] && break; [ "$4" = 0 ] && { echo "PROCESS ENDED WITHOUT DONE"; break; }
  [ "$5" = 0 ] && [ "$6" = 0 ] && idle=$((idle+1)) || idle=0
  [ $idle -ge 20 ] && { echo "GPU IDLE 5 MIN"; break; }
  sleep 15
done
ssh -o ConnectTimeout=10 t120h-m10 "cat ~/q4/g/$1.out"
