# drafts.py LOG ; server log with -lv 5 and a long --spec-draft-n-max: time from one draft token to the next, by position
import re,sys,collections
D=collections.defaultdict(list);prev=None
for l in open(sys.argv[1],errors="replace"):
    m=re.match(r"(\d+)\.(\d+)\.(\d+)\.(\d+) ",l)
    if not m: continue
    t=(int(m[1])*60+int(m[2]))*1000+int(m[3])+int(m[4])/1000
    c=re.search(r"draft candidate\s+0, pos\s+(\d+)",l)
    if c:
        p=int(c[1])
        if prev and prev[0]==p-1: D[p].append(t-prev[1])
        prev=(p,t)
for p,v in sorted(D.items()): v.sort(); print("draft %d: n %d median %.2f p10 %.2f p90 %.2f ms"%(p+1,len(v),v[len(v)//2],v[len(v)//10],v[int(len(v)*.9)]))
