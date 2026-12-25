#!/bin/bash
# MTP on the final build (four models) and on the baseline build (base model), N=8 on GPUs 0-7
D=$(cd "$(dirname "$0")" && pwd)
F=~/llama.cpp-m10-rmv/build-nccl/bin
O=~/llama.cpp-m10-base0/build-nccl/bin
for v in base rf16 v5o v2o base0; do
  [ -e ~/v2/ABORT ] && exit 3
  B=$F
  case $v in
    base) M=~/models/bench/Qwen3.6-35B-A3B-MTP-UD-Q4_K_XL.gguf ;;
    rf16) M=~/models/requant/35B-A3B-MTP-UD-rf16.gguf ;;
    base0) M=~/models/bench/Qwen3.6-35B-A3B-MTP-UD-Q4_K_XL.gguf; B=$O ;;
    *) M=~/models/requant/35B-A3B-MTP-$v.gguf ;;
  esac
  B=$B G=0,1,2,3,4,5,6,7 M=$M OUT=$D/n8_$v bash $D/run.sh
done
echo ALL_DONE >> $D/all.txt
