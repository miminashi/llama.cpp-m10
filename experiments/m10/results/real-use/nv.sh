# usage: nv.sh BUILD NPROMPT OUT ; kernel time and count per decode on GPU 0 of the split (graphs off)
export GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1 LLAMA_SPLIT_ATTN_REPLICAS=1 LLAMA_SPLIT_EXPERT_REPLICAS=1 NCCL_PROTO=LL NCCL_DEBUG=ERROR CUDA_VISIBLE_DEVICES=0,2,3,4,6,12,13,14 GGML_CUDA_DISABLE_GRAPHS=1
R=20; /usr/local/cuda/bin/nvprof --print-gpu-trace --csv --normalized-time-unit us --log-file $3.csv $1/bin/llama-bench -m ~/models/bench/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf -ngl 99 -sm tensor -fa 1 -p $2 -n 0 -r $R -o md > $3.txt 2>&1
python3 -I - $3.csv <<"P"
import csv,sys,collections,re
rows=[l for l in open(sys.argv[1]) if not l.startswith("==")]
r=list(csv.reader(rows)); h=r[0]; ix={k:i for i,k in enumerate(h)}
D=r[2:]; dev=ix["Device"]; nm=ix["Name"]; du=ix["Duration"]; st=ix["Start"]
g=[x for x in D if len(x)>nm and x[dev]==D[len(D)//2][dev]]
t1=max(float(x[st]) for x in g)
# last 10 decodes: split by the lm head (largest gap free): use the last half of the time window of the runs
k=[(float(x[st]),float(x[du]),x[nm]) for x in g]
heads=[s for s,d,n in k if "mvq8s" in n]
s0,s1=heads[-11],heads[-1]
c=collections.Counter(); t=collections.Counter()
for s,d,n in k:
    if s0<=s<s1:
        n=re.sub(r"\[\d+\]$","",n).strip(); n=re.sub(r"\(.*","",n) if not n.startswith("[") else n; c[n[:95]]+=1; t[n[:95]]+=d
N=10
print("wall/decode ms",(s1-s0)/N/1e3,"busy",sum(t.values())/N/1e3,"launches",sum(c.values())/N)
for n,v in t.most_common(26): print(f"{v/N/1e3:7.3f} ms {c[n]/N:6.1f}  {n}")
P
