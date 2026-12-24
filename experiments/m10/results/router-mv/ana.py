# per-kernel launch count and time per token from an nvprof csv gpu trace (one device)
import csv, sys, re, collections
f, dev = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "0"
rows = []
with open(f) as fh:
    lines = [l for l in fh if not l.startswith("==")]
r = csv.reader(lines)
hdr = next(r); next(r)
iN, iD, iS, iDev, iG, iB = hdr.index("Name"), hdr.index("Duration"), hdr.index("Start"), hdr.index("Device"), hdr.index("Grid X"), hdr.index("Block X")
for x in r:
    if x[iDev] != f"Tesla M10 ({dev})" or x[iN].startswith("[CUDA"):
        continue
    rows.append((float(x[iS]), float(x[iD]), x[iN], x[iG], x[iB]))
rows.sort()
def short(n):
    n = re.sub(r"\(.*$", "", n)
    n = re.sub(r"^void ", "", n)
    return n[:110]
# tokens: count of get_rows kernels on f32 embedding? use the most common "once per token" marker given as argv[3]
marker = sys.argv[3] if len(sys.argv) > 3 else "k_get_rows"
idx = [i for i, x in enumerate(rows) if marker in x[2]]
print("marker count", len(idx))
# take last 16 tokens
nt = int(sys.argv[4]) if len(sys.argv) > 4 else 16
start = idx[-nt-1]; end = idx[-1]
sel = rows[start:end]
cnt = collections.Counter(); tim = collections.Counter()
for s, d, n, g, b in sel:
    k = short(n) + f" <{g}x{b}>"
    cnt[k] += 1; tim[k] += d
print("tokens", nt, "kernels/token", len(sel)/nt, "busy us/token", sum(tim.values())/nt, "wall us/token", (sel[-1][0]-sel[0][0])/nt)
for k, c in sorted(cnt.items(), key=lambda kv: -tim[kv[0]]):
    print(f"{c/nt:7.1f} {tim[k]/nt:9.1f} {tim[k]/c:7.2f}  {k}")
