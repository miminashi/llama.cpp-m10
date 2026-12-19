#!/bin/bash
# Paired llama-bench A/B on t120h-m10: A = a git ref (the base), B = the current working tree.
# Both builds run on the same GPUs (4 single GPUs, one per board, and 2 groups of 4), the summary gives per-GPU ratios B/A.
# Usage: ab.sh <label> <base_ref>   (env AB_ARGS / AB_SKIP4 are passed to remote_ab.sh)
#   results go to experiments/m10/results/<label>-ab/
# Exit codes: 0 = ok, 1 = sync/build failed, 3 = aborted (GPU too hot)
set -u

LABEL=$1
BASE=$2
H=t120h-m10
ROOT=$(git rev-parse --show-toplevel)
LOCAL_OUT=$ROOT/experiments/m10/results/$LABEL-ab
REMOTE_OUT=m10-bench/results/$LABEL-ab
EXPORT=$(mktemp -d)
trap 'rm -rf "$EXPORT"' EXIT

cd "$ROOT"
mkdir -p "$LOCAL_OUT"
{ echo "A: $(git rev-parse --short "$BASE") ($BASE)"; echo "B: $(git rev-parse --short HEAD) + working tree"; git diff HEAD --stat; } > "$LOCAL_OUT/commit.txt"
git archive "$BASE" | tar -x -C "$EXPORT" || exit 1

EXCL=(--exclude '/build*/' --exclude '/report/' --exclude '/experiments/m10/results/' --exclude '.git/')
# -c without -t: changed files get a new mtime so make rebuilds them even if the local mtime is older
rsync -rlpz -c --delete "${EXCL[@]}" "$EXPORT/" $H:~/m10-ab-base/ || exit 1
rsync -rlpz -c --delete "${EXCL[@]}" ./ $H:~/llama.cpp-m10/ || exit 1
scp -q experiments/m10/remote_ab.sh $H:~/m10-bench/remote_ab.sh || exit 1

for d in m10-ab-base llama.cpp-m10; do
    ssh $H "cd ~/$d && export PATH=/usr/local/cuda-12.8/bin:\$PATH && \
        { [ -d build ] || cmake -B build -DGGML_NATIVE=ON -DGGML_CUDA=ON -DGGML_CUDA_FA_ALL_QUANTS=ON -DCMAKE_CUDA_ARCHITECTURES=50 -DLLAMA_BUILD_TESTS=ON; } > /tmp/m10-cmake-$d.log 2>&1 && \
        cmake --build build --config Release -j 32 --target llama-bench > /tmp/m10-build-$d.log 2>&1" &
done
fail=0
for j in $(jobs -p); do wait $j || fail=1; done
if [ $fail -ne 0 ]; then
    ssh $H 'grep -h -E "error" /tmp/m10-build-*.log | head -20'
    exit 1
fi

echo "llama-bench args: ${AB_ARGS:-default}" >> "$LOCAL_OUT/commit.txt"
ssh $H "rm -rf ~/$REMOTE_OUT; AB_ARGS='${AB_ARGS:-}' AB_SKIP4=${AB_SKIP4:-0} bash ~/m10-bench/remote_ab.sh ~/$REMOTE_OUT ~/m10-ab-base ~/llama.cpp-m10"
rc=$?
rsync -az $H:~/$REMOTE_OUT/ "$LOCAL_OUT/"
python3 -I "$ROOT/experiments/m10/ab_summarize.py" "$LOCAL_OUT" > "$LOCAL_OUT/summary.md"
cat "$LOCAL_OUT/summary.md"
exit $rc
