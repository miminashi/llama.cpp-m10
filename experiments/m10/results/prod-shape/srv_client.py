import json, sys, time, threading, urllib.request

port, npar, src = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
text = open(src, encoding="utf-8", errors="ignore").read()
URL = f"http://127.0.0.1:{port}/v1/chat/completions"


def req(msgs, n, seed=1):
    body = {"messages": msgs, "temperature": 0.6, "top_p": 0.95, "top_k": 20, "seed": seed, "max_tokens": n,
            "chat_template_kwargs": {"enable_thinking": False}}
    t0 = time.time()
    r = json.loads(urllib.request.urlopen(urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=3600).read())
    t = r["timings"]
    t["wall"] = time.time() - t0
    return t


def doc(nchar, tag):
    return [{"role": "user", "content": f"[{tag}]\n" + text[:nchar] + "\n\nSummarize what this code does in 5 bullet points."}]


def show(label, t):
    print(label, json.dumps({k: round(v, 2) if isinstance(v, float) else v for k, v in t.items()}), flush=True)


if npar == 1:
    for nchar in (4000, 30000, 110000):
        m = doc(nchar, f"run{time.time()}")
        show(f"cold_{nchar}", req(m, 1))
        show(f"cached_{nchar}", req(m, 1))
        m2 = m + [{"role": "assistant", "content": "OK."}, {"role": "user", "content": "Now list the public functions."}]
        show(f"extend_{nchar}", req(m2, 1))
        show(f"gen256_{nchar}", req(m2, 256))
else:
    for rnd in range(2):
        res = [None] * npar
        def w(i):
            res[i] = req(doc(4000, f"slot{i}-r{rnd}-{time.time()}"), 256, seed=i + 1)
        th = [threading.Thread(target=w, args=(i,)) for i in range(npar)]
        t0 = time.time()
        [x.start() for x in th]
        [x.join() for x in th]
        wall = time.time() - t0
        tot = sum(r["predicted_n"] for r in res)
        for i, r in enumerate(res):
            show(f"r{rnd}_slot{i}", r)
        print(f"r{rnd}_aggregate tokens={tot} wall={wall:.2f} agg_tps={tot / wall:.2f}", flush=True)
