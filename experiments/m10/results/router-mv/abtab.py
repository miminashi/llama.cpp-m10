# table of llama-bench jsonl results: <dir> -> per round pp512 / tg128 t/s for each build, mean and ratio to A
import json, sys, glob, os, re, statistics as st
d = sys.argv[1]
res = {}
for f in sorted(glob.glob(os.path.join(d, "*.jsonl"))):
    m = re.match(r"(\w+?)_r(\d+)\.jsonl", os.path.basename(f))
    if not m:
        continue
    for l in open(f):
        j = json.loads(l)
        t = "pp" if j["n_prompt"] > 0 else "tg"
        res.setdefault((m.group(1), t), {})[int(m.group(2))] = j["avg_ts"]
builds = sorted({b for b, _ in res})
rounds = sorted({r for v in res.values() for r in v})
for t in ("pp", "tg"):
    print(f"## {t}")
    print("| round | " + " | ".join(builds) + " |")
    for r in rounds:
        print(f"| r{r} | " + " | ".join(f"{res.get((b, t), {}).get(r, float('nan')):.2f}" for b in builds) + " |")
    means = {b: st.mean(res[(b, t)].values()) for b in builds if (b, t) in res}
    sds = {b: (st.stdev(res[(b, t)].values()) if len(res[(b, t)]) > 1 else 0) for b in means}
    print("| mean | " + " | ".join(f"{means[b]:.2f} +- {sds[b]:.2f}" for b in builds) + " |")
    print("| vs A | " + " | ".join(f"{(means[b] / means['A'] - 1) * 100:+.2f}%" for b in builds) + " |")
    if t == "tg":
        print("| ms/token | " + " | ".join(f"{1000 / means[b]:.3f}" for b in builds) + " |")
    print()
