#!/bin/bash
# sync.sh NAME ; send the working tree to t120h-m10:~/llama.cpp-m10-NAME and build it
R=$(cd "$(dirname "$0")/../../../.." && pwd); S=${2:-ru}
# the link is slow: start from a source tree that is already there
ssh t120h-m10 "[ -f llama.cpp-m10-$1/.seeded ] || { rsync -a --exclude /build-nccl --exclude '*.log' llama.cpp-m10-$S/ llama.cpp-m10-$1/ && touch llama.cpp-m10-$1/.seeded; }"
rsync -az --delete --exclude '/build*' --exclude .git --exclude /report --exclude /experiments --exclude .seeded --exclude '*.log' $R/ t120h-m10:llama.cpp-m10-$1/
scp -q $R/experiments/m10/results/qwen4/build.sh t120h-m10:q4/g/ && ssh t120h-m10 "bash ~/q4/g/build.sh ~/llama.cpp-m10-$1"
