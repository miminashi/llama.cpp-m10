#!/bin/bash
# build q8bench on t120h-m10 from the synced tree
cd ~/llama.cpp-m10-mss/experiments/m10/results/mmvq-slice-shape && export PATH=/usr/local/cuda-12.8/bin:$PATH && nvcc -O3 -arch=sm_50 -std=c++17 -Wno-deprecated-gpu-targets -I ../../../../ggml/include -I ../../../../ggml/src -I ../../../../ggml/src/ggml-cuda q8bench.cu -o ~/q8bench "$@"
