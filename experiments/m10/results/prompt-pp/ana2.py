import sys,collections
sys.argv=[sys.argv[0],sys.argv[1]]
exec(open('/home/llm/lc3/ana_pp.py').read().split('# last batch window')[0])
import re
def nm(n):
    n=re.sub(r'\[clone.*|\[\d+\]$','',n); n=re.sub(r'^(void|_ZN)\s*','',n); return re.sub(r'\(.*','',n)[:60]
by={d:sorted([r for r in rows if r[2]==d],key=lambda r:r[0]) for d in devs}
ar={d:[r for r in by[d] if 'AllReduce' in r[3]['Name']][-79:] for d in devs}
n=min(len(v) for v in ar.values()); ar={d:v[-n:] for d,v in ar.items()}
print('allreduce',n)
# keep the last 78 = one batch
N=78
segs=[]; tot=collections.Counter(); perd=collections.defaultdict(float); idle=collections.defaultdict(float)
true=0; crit=0
for i in range(n-N,n):
    ends=[ar[d][i][0]+ar[d][i][1] for d in devs]; st=[ar[d][i][0] for d in devs]
    true+=max(ends)-max(st)
    if i>n-N:
        p=[ar[d][i-1][0]+ar[d][i-1][1] for d in devs]
        crit+=max(st)-max(p)
    for d in devs:
        lo=ar[d][i-1][0]+ar[d][i-1][1] if i>0 else 0; hi=ar[d][i][0]
        b=0;e=lo
        for r in by[d]:
            if r[0]>=hi: break
            if r[0]<lo: continue
            s=max(r[0],e); x=r[0]+r[1]
            if x>e: b+=x-s; e=x
        if i>n-N: perd[d]+=b; idle[d]+=hi-lo-b
print('true allreduce ms (last start -> last end)',true/1e3,' critical compute ms',crit/1e3)
for d in devs: print(d,'busy between',round(perd[d]/1e3,1),'idle between',round(idle[d]/1e3,1),'allreduce',round(sum(r[1] for r in ar[d][-N:])/1e3,1))
# timeline of one layer pair on device 3
d=devs[3]; k=n-40
lo=ar[d][k][0]; hi=ar[d][k+3][0]+5
c=0;prev=None
for r in by[d]:
    if lo<=r[0]<=hi:
        q=r[3]; key=nm(q['Name'])
        print(f"{(r[0]-lo)/1e3:8.3f} {r[1]/1e3:7.3f} {key} g={q['Grid X']},{q['Grid Y']},{q['Grid Z']} {q['Size']}")
