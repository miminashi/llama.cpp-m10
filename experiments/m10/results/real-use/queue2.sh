#!/bin/bash
# queue2.sh ; after acc: rest of tg (64k), breakdown of the MTP round, continuous load with the current cooling mode
cd ~/ru; until grep -q ACC_DONE acc/progress.txt; do sleep 3; done
sed 's/for r in 1 2 3; do for d in 0 32768 65536/for r in 1; do for d in 65536/' final.sh > tg64.sh; bash tg64.sh tg
mkdir -p prof; for n in base new; do [ $n = base ] && s="base=$HOME/pf/base/build-nccl,MTP_PROF=2" || s="new=$HOME/pf/new/build-nccl,MTP_PROF=2,NCCL_PROTO=Simple;-ub 1344 -b 2688"; DEPTHS=0 bash bench.sh prof 1 "$s"; done; echo PROF_DONE >> prof/progress.txt
bash cool.sh optimal 600; echo COOL_DONE >> cool/progress.txt
