#!/bin/bash
# final sequence: test-backend-ops (GPU 12), tg/pp A / B49 / F N=8 (6 rounds), PPL/KLD ub512 and ub1 (A vs F), MTP check (A vs F)
D=$(dirname $0)
$D/tbo.sh || exit $?
L=$HOME/llama.cpp-m10-lr/build-nccl/bin
CFGS="A=$HOME/llama.cpp-m10-shx/build-nccl/bin B49=$HOME/lr/bin49 F=$L" NR=6 TAG=final $D/abn.sh || exit $?
UB=512 CH=10 TAG=final $D/ppl.sh || exit $?
UB=1 CH=10 TAG=final $D/ppl.sh || exit $?
OUTD=final $D/mtp.sh || exit $?
echo RUN_DONE
