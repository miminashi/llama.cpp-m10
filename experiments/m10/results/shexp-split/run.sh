#!/bin/bash
# full sequence: tg/pp A/B N=8 (4 rounds), N=4 (1 round), KLD ub512 40 chunks, PPL ub1 10 chunks
D=$(dirname $0)
NR=4 TAG=n8 $D/ab.sh || exit $?
G=0,1,2,3 NR=1 TAG=n4 $D/ab.sh || exit $?
UB=512 CH=40 $D/ppl.sh || exit $?
UB=1 CH=10 $D/ppl.sh || exit $?
echo RUN_DONE
