# gpumon.sh OUT ; every 10 s: clock, temperature, power and throttle reasons of the 8 GPUs, until no chain runs
G=0,2,3,4,6,12,13,14
while pgrep -f "^bash chain" > /dev/null; do
  echo "$(date +%H:%M:%S) cpu $(sort -t: -k2 -n /proc/cpuinfo | awk '/cpu MHz/{m=$4>m?$4:m}END{printf "%d",m}') | $(nvidia-smi -i $G --query-gpu=clocks.sm,temperature.gpu,power.draw,clocks_throttle_reasons.active --format=csv,noheader,nounits | awk -F', ' '{sub(/0x0+/,"",$4); printf "%s/%s/%d/%s ",$1,$2,$3,$4}')"
  sleep 10
done > $1
