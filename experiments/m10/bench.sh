#!/bin/bash
# Sync the working tree to t120h-m10, build, run the standard suite and fetch the results.
# Usage: bench.sh <label> [quick]
#   results go to experiments/m10/results/<label>/
# Exit codes: 0 = ok, 1 = sync/build failed, 2 = correctness failed, 3 = aborted (GPU too hot)
set -u

LABEL=$1
MODE=${2:-full}
H=t120h-m10
ROOT=$(git rev-parse --show-toplevel)
LOCAL_OUT=$ROOT/experiments/m10/results/$LABEL
REMOTE_OUT=m10-bench/results/$LABEL

cd "$ROOT"
mkdir -p "$LOCAL_OUT"
git rev-parse --short HEAD > "$LOCAL_OUT/commit.txt"
git diff HEAD --stat >> "$LOCAL_OUT/commit.txt"

# -c without -t: changed files get a new mtime so make rebuilds them even if the local mtime is older
rsync -rlpz -c --delete --exclude '/build*/' --exclude '/report/' --exclude '/experiments/m10/results/' --exclude '.git/' ./ $H:~/llama.cpp-m10/ || exit 1
scp -q experiments/m10/remote_bench.sh $H:~/m10-bench/remote_bench.sh || exit 1

ssh $H 'cd ~/llama.cpp-m10 && export PATH=/usr/local/cuda-12.8/bin:$PATH && \
    { [ -d build ] || cmake -B build -DGGML_NATIVE=ON -DGGML_CUDA=ON -DGGML_CUDA_FA_ALL_QUANTS=ON -DCMAKE_CUDA_ARCHITECTURES=50 -DLLAMA_BUILD_TESTS=ON; } > /tmp/m10-cmake.log 2>&1 && \
    cmake --build build --config Release -j 32 --target llama-bench test-backend-ops > /tmp/m10-build.log 2>&1'
if [ $? -ne 0 ]; then
    ssh $H 'grep -E "error" /tmp/m10-build.log | head -20'
    exit 1
fi

ssh $H "rm -rf ~/$REMOTE_OUT; bash ~/m10-bench/remote_bench.sh ~/$REMOTE_OUT $MODE"
rc=$?
rsync -az $H:~/$REMOTE_OUT/ "$LOCAL_OUT/"
python3 -I "$ROOT/experiments/m10/summarize.py" "$LOCAL_OUT" > "$LOCAL_OUT/summary.md"
cat "$LOCAL_OUT/summary.md"
exit $rc
