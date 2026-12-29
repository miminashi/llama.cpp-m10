#!/bin/bash
# build.sh SRC_DIR ; on the server: configure like the -ru build, only the needed targets
cd $1 || exit 1; [ -f build-nccl/CMakeCache.txt ] || { N=$(grep -iE "^(NCCL|CMAKE_PREFIX)[A-Z_]*:[A-Z]+=." ~/llama.cpp-m10-ru/build-nccl/CMakeCache.txt | grep -v ADVANCED | sed 's/^/-D/')
  cmake -B build-nccl -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_CUDA=ON -DGGML_CUDA_NCCL=ON -DGGML_CUDA_FA_ALL_QUANTS=ON -DCMAKE_CUDA_ARCHITECTURES=50 -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc $N > cmake.log 2>&1 || { tail cmake.log; exit 1; }; }
cmake --build build-nccl -j ${J:-28} -t ${T:-llama-server llama-bench llama-perplexity test-backend-ops} > build.log 2>&1; r=$?; grep -E "error|Error" build.log | head; echo "BUILD rc=$r"
