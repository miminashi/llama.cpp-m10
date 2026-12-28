import csv,sys,collections,re
r=csv.reader(l for l in open(sys.argv[1]) if not l.startswith("=="));h=next(r);ix={k:i for i,k in enumerate(h)};next(r)
nm,du,st,dv=ix["Name"],ix["Duration"],ix["Start"],ix["Device"]
k=[]
for x in r:
    if len(x)>nm and "(0)" in x[dv] and x[st]: k.append((float(x[st]),float(x[du]),re.sub(r"\s*\[\d+\]$","",x[nm])))
k.sort(); hs=[s for s,_,n in k if "mvg<mmv_nodp4a::q6_K, int=2, int=1>" in n]; N=int(sys.argv[2])
print("heads",len(hs)); s0,s1=hs[-N-1],hs[-1]; c=collections.Counter();t=collections.Counter()
for s,d,n in k:
    if s0<=s<s1:
        n=n if n.startswith("[") else re.sub(r"\((?!anonymous).*","",n); n=n[:120]; c[n]+=1; t[n]+=d
print("wall %.1f busy %.1f"%((s1-s0)/N/1e3,sum(t.values())/N/1e3))
for n,v in t.most_common(14): print("%8.3f ms %6.1f  %s"%(v/N/1e3,c[n]/N,n))
