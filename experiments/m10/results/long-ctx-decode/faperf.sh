#!/bin/bash
# usage: faperf.sh <build dir> [gpu]
B=$1; G=${2:-12}
CUDA_VISIBLE_DEVICES=$G $B/bin/test-backend-ops perf -o FLASH_ATTN_EXT -b CUDA0 -p 'hsk=256,hsv=256,nh=1,nr23=\[8,1\],kv=(512|1024|2048|4096|16384|32768),nb=1,' 2>&1 | grep "FLASH_ATTN" | sed -e 's/,mask.*type_K=/ K=/' -e 's/,type_V.*:/ :/'
