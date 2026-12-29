# seg.py CSV N [LAST] ; per segment between flat all-reduces: kernel time of each GPU, the slowest GPU, and what it runs more of than the mean
import csv,sys,collections,re
r=csv.reader(l for l in open(sys.argv[1]) if not l.startswith("=="));h=next(r);ix={k:i for i,k in enumerate(h)};next(r)
nm,du,st,dv=ix["Name"],ix["Duration"],ix["Start"],ix["Device"]
D=collections.defaultdict(list)
for x in r:
    if len(x)>nm and x[st]:
        n=re.sub(r"\s*\[\d+\]$","",x[nm]); n=n if n.startswith("[") else re.sub(r"\((?!anonymous).*","",n)
        D[re.search(r"\((\d+)\)",x[dv]).group(1)].append((float(x[st]),float(x[du]),n.replace("void ","").replace("mmv_nodp4a::","")[:60]))
N=int(sys.argv[2]); S={}
for d,k in D.items():
    k.sort(); hs=[i for i,x in enumerate(k) if "dsv4_hc_pre<" in x[2]][::80]; L=int(sys.argv[3]) if len(sys.argv)>3 else len(hs)-1
    ev=[]
    for e in range(L-N,L):
        seg=[collections.Counter()]; ar=[]
        for s,t,n in k[hs[e]:hs[e+1]]:
            if "ar_flat" in n: ar.append(t); seg.append(collections.Counter())
            else: seg[-1][n]+=t
        ev.append((seg,ar))
    S[d]=ev
ds=sorted(S,key=int); print("dev      kernels  allreduce  (ms/eval)")
for d in ds: print("%3s %10.2f %10.2f"%(d,sum(sum(c.values()) for sg,_ in S[d] for c in sg)/N/1e3,sum(sum(a) for _,a in S[d])/N/1e3))
tot=collections.Counter(); mx=mn=armin=0; ex=[collections.Counter(),collections.Counter()]; m2=[0,0]; a2=[0,0]; slow=[collections.Counter(),collections.Counter()]
for e in range(N):
    ns=len(S[ds[0]][e][0]); assert all(len(S[d][e][0])==ns for d in ds)
    for i in range(ns):
        v={d:sum(S[d][e][0][i].values()) for d in ds}; w=max(v,key=v.get); a=sum(v.values())/len(v); m2[i%2]+=v[w]; a2[i%2]+=a; slow[i%2][w]+=1
        for n in set().union(*(S[d][e][0][i] for d in ds)): ex[i%2][n]+=S[w][e][0][i][n]-sum(S[d][e][0][i][n] for d in ds)/len(ds)
    armin+=sum(min(S[d][e][1][i] for d in ds) for i in range(ns-1))
print("all-reduce of the last GPU to arrive (no wait): %.2f ms/eval"%(armin/N/1e3))
for p in 0,1:
    print("segments %d mod 2: sum of the slowest GPU %.2f, of the mean %.2f, gap %.2f ms/eval; slowest: %s"%(p,m2[p]/N/1e3,a2[p]/N/1e3,(m2[p]-a2[p])/N/1e3,dict(slow[p])))
    for n,t in ex[p].most_common(8): print("   %+7.3f  %s"%(t/N/1e3,n))
