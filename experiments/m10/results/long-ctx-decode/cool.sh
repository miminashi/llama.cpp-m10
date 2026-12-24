#!/bin/bash
# wait until GPUs in $1 are <= 65 C
G=${1:-0,1,2,3,4,5,6,7}
until [ $(nvidia-smi -i $G --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1) -le 65 ]; do sleep 5; done
