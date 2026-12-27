#!/bin/bash
# Active time of the current goal. usage: worktime.sh start|stop|show ; time between stop and start (paused) is not counted
set -eu
F=$(cd "$(dirname "$0")" && pwd)/worktime.log
LIMIT_H=${LIMIT_H:-24}
touch "$F"
last=$(tail -n 1 "$F" | cut -d' ' -f1)
case "${1:-show}" in
  start) [ "$last" = start ] || echo "start $(date +%s) $(TZ=Asia/Tokyo date +%Y-%m-%dT%H:%M:%S+09:00)" >> "$F" ;;
  stop)  [ "$last" != start ] || echo "stop $(date +%s) $(TZ=Asia/Tokyo date +%Y-%m-%dT%H:%M:%S+09:00)" >> "$F" ;;
  show) ;;
  *) echo "usage: $0 start|stop|show" >&2; exit 2 ;;
esac
awk -v now="$(date +%s)" -v lim="$LIMIT_H" '
  $1=="start"{s=$2; on=1} $1=="stop"&&on{t+=$2-s; on=0}
  END{ if(on) t+=now-s; printf "active %.2f h / %d h (%s)%s\n", t/3600, lim, on?"running":"stopped", t>=lim*3600?" LIMIT_REACHED":"" }' "$F"
