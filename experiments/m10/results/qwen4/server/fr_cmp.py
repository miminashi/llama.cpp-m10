# usage: fr_cmp.py RESULT_DIR TOKEN_DIR A B [TEXT...] ; acceptance on fixed answers, errors by question (24 per text)
import sys, os, math
rd, td, A, B = sys.argv[1:5]
def load(k, s):
    tok = [tuple(map(int, l.split())) for l in open(f'{td}/{k}.tok')]
    q = []; n = -1
    for i, (t, f) in enumerate(tok):
        if f and not tok[i-1][1]: n += 1
        q.append(n if f else -1)
    R = [tuple(map(int, l.split())) for l in open(f'{rd}/{k}_{s}.txt')]
    assert all(r[4] == tok[r[0]+1][0] and r[5] == tok[r[0]+2][0] for r in R)
    return [(q[r[0]+1], r) for r in R if q[r[0]+1] >= 0 and q[r[0]+1] == q[r[0]+2]]
M = {'accepted/drafted': lambda r: (r[1] == r[4])*(1 + (r[2] == r[5]))/2, 'd1=text': lambda r: float(r[1] == r[4]), 'target=text': lambda r: float(r[3] == r[4]), 'd1=target': lambda r: float(r[1] == r[3])}
def report(name, pa, pb):
    n = len(pa); out = []
    for m, h in M.items():
        d = {}
        for (q, x), (_, y) in zip(pa, pb): d.setdefault(q, []).append(h(y) - h(x))
        tot = sum(map(sum, d.values())); mean = tot/n; G = len(d)
        se = math.sqrt(G/(G-1)*sum((sum(v) - mean*len(v))**2 for v in d.values()))/n
        out.append(f'{m} {100*sum(h(x) for _, x in pa)/n:.2f} -> {100*sum(h(y) for _, y in pb)/n:.2f} ({100*mean:+.2f} +- {100*se:.2f})')
    print(f'{name:9s} n={n} ' + ' | '.join(out))
PA = []; PB = []
for i, k in enumerate(sys.argv[5:] or ('code_32', 'prose_32', 'code_64', 'prose_64')):
    if not all(os.path.exists(f'{rd}/{k}_{s}.txt') for s in (A, B)): continue
    a, b = load(k, A), load(k, B); assert [x[1][0] for x in a] == [x[1][0] for x in b]
    report(k, a, b); PA += [((i, q), r) for q, r in a]; PB += [((i, q), r) for q, r in b]
if PA: report('total', PA, PB)
