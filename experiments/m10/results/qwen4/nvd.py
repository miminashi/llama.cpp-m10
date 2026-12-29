# nvd.py CSV N [LAST] ; GPU time per kernel in N evaluations that end before evaluation LAST (default: the last one).
# An evaluation has 80 hc_pre launches, so evaluations are cut at every 80th one
import csv,sys,collections,re
r=csv.reader(l for l in open(sys.argv[1]) if not l.startswith("=="));h=next(r);ix={k:i for i,k in enumerate(h)};next(r)
nm,du,st,dv=ix["Name"],ix["Duration"],ix["Start"],ix["Device"]
k=sorted((float(x[st]),float(x[du]),re.sub(r"\s*\[\d+\]$","",x[nm])) for x in r if len(x)>nm and "(0)" in x[dv] and x[st])
N=int(sys.argv[2]); hs=[s for s,_,n in k if "dsv4_hc_pre<" in n][::80]; L=int(sys.argv[3]) if len(sys.argv)>3 else len(hs)-1
print("evaluations",len(hs)); s0,s1=hs[L-N],hs[L]; c=collections.Counter();t=collections.Counter()
for s,d,n in k:
    if s0<=s<s1:
        n=n if n.startswith("[") else re.sub(r"\((?!anonymous).*","",n); n=n[:110]; c[n]+=1; t[n]+=d
print("wall/eval %.1f busy %.1f launches %.0f"%((s1-s0)/N/1e3,sum(t.values())/N/1e3,sum(c.values())/N))
for n,v in t.most_common(26): print("%8.3f ms %6.1f  %s"%(v/N/1e3,c[n]/N,n))
