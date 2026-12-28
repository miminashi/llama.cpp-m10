# usage: q4nv.py CSV DECODES ; GPU time per kernel in the last DECODES decodes (split at the largest launch count period)
import csv,sys,collections,re
r=list(csv.reader(l for l in open(sys.argv[1]) if not l.startswith("==")));h=r[0];ix={k:i for i,k in enumerate(h)}
nm,du,st,dv=ix["Name"],ix["Duration"],ix["Start"],ix["Device"]
D=[x for x in r[2:] if len(x)>nm and x[st]]
dev=collections.Counter(x[dv] for x in D).most_common(1)[0][0]
k=sorted((float(x[st]),float(x[du]),re.sub(r"\s*\[\d+\]$","",x[nm])) for x in D if x[dv]==dev)
N=int(sys.argv[2])
# the marker is a kernel launched once per decode: present exactly runs+warmup times; take the one that occurs latest in the decode
cnt=collections.Counter(n for _,_,n in k); per=collections.Counter(cnt.values())
cand=[n for n,c in cnt.items() if N<c<=N*2+4 and not n.startswith("[")]
last={n:max(s for s,_,m in k if m==n) for n in cand}
mk=max(cand,key=lambda n:last[n]) if cand else None
if mk is None: print("no marker",cnt.most_common(40)); sys.exit()
hs=[s for s,_,n in k if n==mk]; s0,s1=hs[-N-1],hs[-1]
c=collections.Counter();t=collections.Counter()
for s,d,n in k:
    if s0<=s<s1:
        n=n if n.startswith("[") else re.sub(r"\((?!anonymous).*","",n); n=n[:110]; c[n]+=1; t[n]+=d
print("marker",mk[:70],"device",dev,"wall/decode ms %.2f busy %.2f launches %.0f"%((s1-s0)/N/1e3,sum(t.values())/N/1e3,sum(c.values())/N))
for n,v in t.most_common(34): print("%7.3f ms %6.1f  %s"%(v/N/1e3,c[n]/N,n))
