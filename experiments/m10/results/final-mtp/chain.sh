#!/bin/bash
# after the soak: ladder, then MTP; each step under the watchdog
until grep -q SUS_DONE ~/sus/soak/done.txt 2>/dev/null || ! pgrep -f "[b]ash run.sh" >/dev/null; do sleep 30; done
[ -e ~/v2/ABORT ] && exit 3
bash ~/ladder/ladder.sh > ~/ladder/run.log 2>&1 & P=$!
~/v2/wdpid.sh $P 0,1,2,3,4,5,6,7 & wait $P
[ -e ~/v2/ABORT ] && exit 3
bash ~/fin/all.sh > ~/fin/run.log 2>&1 & P=$!
~/v2/wdpid.sh $P 0,1,2,3,4,5,6,7 & wait $P
echo CHAIN_DONE > ~/fin/chain.txt
