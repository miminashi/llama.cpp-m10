# rounds.py LOG ; server log with -lv 5: time of the parts of a speculative round
import re,sys
def ts(l):
    m=re.match(r"(?:(\d+)\.)?(\d+)\.(\d+)\.(\d+)\.(\d+) ",l) or None
    if m: return ((int(m[1] or 0)*60+int(m[2]))*60+int(m[3]))*1000+int(m[4])+int(m[5])/1000
    m=re.match(r"(\d+)\.(\d+)\.(\d+)\.(\d+) ",l)
    return (int(m[1])*60+int(m[2]))*1000+int(m[3])+int(m[4])/1000 if m else None
R=[];prev=None;e={}
for l in open(sys.argv[1],errors="replace"):
    t=ts(l)
    if t is None: continue
    if "draft candidate   0, pos   0" in l: e["d1"]=t
    elif "called impl draft-mtp" in l: e["d2"]=t
    elif "decode: n_batch" in l: e["v0"]=t
    elif "add accepted tokens" in l: e["v1"]=t
    elif "draft tokens, new n_tokens" in l:
        if prev and len(e)==4: R.append((t-prev,e["d1"]-prev,e["d2"]-e["d1"],e["v1"]-e["v0"]))
        prev=t;e={}
n=len(R); print("rounds",n,"  round / draft 1 (with the MTP batch) / draft 2 / verify, ms")
for nm,f in (("mean",lambda x:sum(x)/n),("median",lambda x:sorted(x)[n//2]),("p10",lambda x:sorted(x)[n//10]),("p90",lambda x:sorted(x)[int(n*.9)])): print("%-7s"%nm," ".join("%7.1f"%f([r[k] for r in R]) for k in range(4)))
