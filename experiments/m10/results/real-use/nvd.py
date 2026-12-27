import csv,sys,re,collections
def load(f):
    r=list(csv.reader(l for l in open(f) if not l.startswith("==")));h=r[0];i={k:j for j,k in enumerate(h)};c=collections.Counter();t=collections.Counter();b=collections.Counter()
    D=[x for x in r[2:] if len(x)>i["Name"] and "(0)" in x[i["Device"]]]
    half=(float(D[0][i["Start"]])+float(D[-1][i["Start"]]))/2
    # second request: after the largest idle gap in the second half is unreliable, use everything after model load
    for x in D:
        n=re.sub(r"\(.*","",x[i["Name"]]) if not x[i["Name"]].startswith("[") else x[i["Name"]]; n=re.sub(r" \[\d+\]$","",n)[:90]
        s=float(x[i["Size"]] or 0)
        c[n]+=1;t[n]+=float(x[i["Duration"]]);b[n]+=s
    return c,t,b
a,b=load(sys.argv[1]),load(sys.argv[2])
print("total ms",sum(a[1].values())/1e3,sum(b[1].values())/1e3)
for n in sorted(set(a[1])|set(b[1]),key=lambda n:-abs(b[1][n]-a[1][n]))[:22]: print(f"{(b[1][n]-a[1][n])/1e3:8.1f} ms  {a[1][n]/1e3:8.1f} -> {b[1][n]/1e3:8.1f}  n {a[0][n]} -> {b[0][n]}  MB {a[2][n]:.0f} -> {b[2][n]:.0f} {n}")
