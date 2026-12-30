# ksweep.py ROUNDS K PROMPT... ; repeats of a prompt on a server started with --spec-draft-n-max K, the prompt is processed once
# the server ignores speculative.n_max of a request
import json,sys,urllib.request
def q(p,k,n):
    d=dict(prompt=p,n_predict=n,temperature=0,cache_prompt=True)
    r=json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8099/completion",json.dumps(d).encode(),{"Content-Type":"application/json"}),timeout=1800)); return r["timings"]
ks=[int(x) for x in sys.argv[2].split(",")]
for f in sys.argv[3:]:
    p=open(f).read(); t=q(p,2,16); print(f.split("/")[-1],"first prompt_n",t["prompt_n"],"prompt %.1f t/s"%t["prompt_per_second"],flush=True); R={k:[] for k in ks}
    for r in range(int(sys.argv[1])):
        for k in (ks if r%2==0 else ks[::-1]):
            t=q(p,k,512); R[k].append(t); dn=t.get("draft_n",0); da=t.get("draft_n_accepted",0)
            print(f.split("/")[-1],"K",k,"prompt_n",t["prompt_n"],"gen %.2f"%t["predicted_per_second"],"draft",dn,"acc %.4f"%(da/dn if dn else 0),"rounds",t["predicted_n"]-da,"ms/round %.1f"%(t["predicted_ms"]/(t["predicted_n"]-da)),flush=True)
    print("==",f.split("/")[-1]," ".join("K%d %.2f"%(k,sum(t["predicted_per_second"] for t in v)/len(v)) for k,v in R.items()),flush=True)
