# final candidate: build, op tests of new and base on the free GPUs together with the KLD, then the Qwen3.6 check
cd ~/q4/g; Q=$HOME/llama.cpp-m10-q4; R=$HOME/llama.cpp-m10-ru
bash build.sh $Q | tee b34.txt; grep -q "BUILD rc=0" b34.txt || { echo CHAIN_DONE; exit 1; }
bash ops.sh $Q/build-nccl/bin ~/q4/g/opn 8 10 11 & a=$!
bash ops.sh $R/build-nccl/bin ~/q4/g/opb 1 5 7 & b=$!
bash kld.sh kf $Q
X="-ub 1024 -b 2048" bash kld.sh kf1024 $Q
wait $a $b
diff <(sed 's/ok=[0-9]* //' opb/sum.txt | sort) <(sed 's/ok=[0-9]* //' opn/sum.txt | sort)
echo CHAIN_DONE
