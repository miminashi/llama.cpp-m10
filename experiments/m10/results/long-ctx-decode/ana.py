# usage: ana.py <sqlite> ; per-kernel time per token in the tg phase
import sqlite3, sys, collections, re
db = sqlite3.connect(sys.argv[1])
names = dict(db.execute("select id, value from StringIds"))
rows = db.execute("select deviceId, start, end, shortName, demangledName from CUPTI_ACTIVITY_KIND_KERNEL order by start").fetchall()
# tg window: after the last batched matmul kernel (prefill)
last_pp = 0
for d, s, e, sn, dn in rows:
    n = names[sn]
    if n.startswith(('mul_mat_q', 'ncclDevKernel', 'sgemm', 'maxwell_sgemm', 'dequantize_block')) or 'mmq' in n:
        last_pp = max(last_pp, e)
tg = [r for r in rows if r[1] > last_pp]
fa = [r for r in tg if 'flash_attn' in names[r[3]] and 'combine' not in names[r[3]] and 'fixup' not in names[r[3]] or 'attend' in names[r[3]]]
ntok = len(fa) / 20.0
print('last_pp', last_pp, 'tg kernels', len(tg), 'fa', len(fa), 'tokens ~', ntok)
per = collections.defaultdict(lambda: collections.defaultdict(float))
for d, s, e, sn, dn in tg:
    per[names[sn]][d] += (e - s) / 1e6
devs = sorted({r[0] for r in tg})
tot = collections.defaultdict(float)
lines = []
for n, m in per.items():
    lines.append((sum(m.values()) / len(devs) / ntok, max(m.values()) / ntok, n))
lines.sort(reverse=True)
print('%-60s %10s %10s' % ('kernel', 'avg ms/tok', 'max-dev'))
for a, mx, n in lines[:30]:
    print('%-60s %10.3f %10.3f' % (n[:60], a, mx))
for d in devs:
    t = sum(m.get(d, 0) for m in per.values()) / ntok
    print('dev', d, 'busy ms/tok %.2f' % t)
t0 = min(r[1] for r in tg); t1 = max(r[2] for r in tg)
print('wall ms/tok %.2f' % ((t1 - t0) / 1e6 / ntok))
