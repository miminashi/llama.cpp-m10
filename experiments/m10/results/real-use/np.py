import json,urllib.request,threading,sys
P=["Write a C function that reverses a linked list.","Explain how rain forms.","List the first 40 prime numbers.","def quicksort(a):","Tell a short story about a fox.","SELECT statement examples:","Describe the city of Kyoto.","1, 2, 4, 8, 16,"]
R=[None]*8
def f(i):
    d=json.dumps(dict(prompt=P[i],n_predict=160,temperature=0,cache_prompt=False)).encode()
    try: R[i]=json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8099/completion",d,{"Content-Type":"application/json"}),timeout=300))
    except Exception as e: R[i]=dict(content="ERR %s"%e,timings={})
if sys.argv[1]=="par":
    T=[threading.Thread(target=f,args=(i,)) for i in range(8)]; [t.start() for t in T]; [t.join() for t in T]
else: [f(i) for i in range(8)]
a=sum(r["timings"].get("draft_n_accepted",0) for r in R); d=sum(r["timings"].get("draft_n",0) for r in R)
print(sys.argv[1],"n",[r["timings"].get("predicted_n") for r in R],"acc",round(a/max(d,1),3),"err",[r["content"][:60] for r in R if r["content"].startswith("ERR")]); print(repr(R[0]["content"][:120]))
