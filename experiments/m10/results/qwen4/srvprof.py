# srvprof.py NAME... ; time per kernel of GPU 0 per speculative round, after the last prompt batch, from the traces of srvprof.sh
import csv,sys,collections,re,json
C=[]
for f in sys.argv[1:]:
    r=csv.reader(l for l in open("nv/%s.csv"%f) if not l.startswith("=="));h=next(r);ix={k:i for i,k in enumerate(h)};next(r)
    nm,du,st,dv=ix["Name"],ix["Duration"],ix["Start"],ix["Device"]
    k=sorted((float(x[st]),float(x[du]),re.sub(r"\s*\[\d+\]$","",x[nm])) for x in r if len(x)>nm and "(0)" in x[dv] and x[st])
    s0=max(s for s,_,n in k if "mmid_nodp4a::mm<" in n)
    t=json.load(open("nv/%s.json"%f))["timings"]; N=t["predicted_n"]-t["draft_n_accepted"]; c=collections.Counter();q=collections.Counter()
    for s,d,n in k:
        if s>s0: n=(n if n.startswith("[") else re.sub(r"\((?!anonymous).*","",n))[:110]; c[n]+=d/N/1e3; q[n]+=1/N
    print("%s: rounds %d, wall %.1f, kernels %.1f, without all-reduce %.1f ms/round"%(f,N,(k[-1][0]-s0)/N/1e3,sum(c.values()),sum(v for n,v in c.items() if "ar_flat" not in n))); C.append((c,q))
if len(C)==2:
    (a,p),(b,q)=C; print("    diff        A        B  launches A/B")
    for n in sorted(set(a)|set(b),key=lambda n:-abs(b[n]-a[n]))[:28]: print("%+8.3f %8.3f %8.3f %6.1f %6.1f  %s"%(b[n]-a[n],a[n],b[n],p[n],q[n],n))
else:
    for n,v in C[0][0].most_common(30): print("%8.3f %6.1f  %s"%(v,C[0][1][n],n))
