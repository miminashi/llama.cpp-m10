# opcount.py DIR... ; counts the results of test-backend-ops case by case (summary lines are left out), one log file per op or type
import glob,os,re,sys
R={}
for d in sys.argv[1:]:
    ok=bad=0; none=[]; nosup=[]; stop=[]; R[d]={}
    for f in sorted(glob.glob(d+"/*.txt")):
        n=os.path.basename(f)[:-4]
        if n in ("sum","done"): continue
        L=re.sub(r"\x1b\[[0-9;]*m","",open(f,errors="replace").read()).split("\n")
        a=sum(bool(re.match(r"\s+\w+\(.*\):.*\bOK\s*$",l)) for l in L); b=sum(bool(re.match(r"\s+\w+\(.*\):.*\bFAIL\s*$",l)) for l in L)
        m=[re.search(r"(\d+)/(\d+) tests passed",l) for l in L]; m=[x.groups() for x in m if x]
        ok+=a; bad+=b; R[d][n]=(a,b)
        if any("no test case matches" in l for l in L): none.append(n)
        elif not m: stop.append((n,a))
        elif m[0]==("0","0"): nosup.append(n)
        elif int(m[0][0])!=a or int(m[0][1])!=a+b: print("  MISMATCH",d,n,a,b,m)
    print(d,"files",len(R[d]),"cases OK",ok,"FAIL",bad,"| no such case:",len(none),*none,"| all unsupported:",*nosup,"| stopped early:",*stop)
if len(R)==2:
    a,b=R.values()
    for n in sorted(set(a)|set(b)):
        if a.get(n)!=b.get(n): print("  differs",n,a.get(n),b.get(n))
