# usage: forced_cmp.py DIR [code] [prose] ; compares the settings that have all of the given texts
import sys, itertools, math, os
K = sys.argv[2:] or ['code', 'prose']
S = [s for s in ('base_512', 'base_1024', 'new_512', 'new_1024') if all(os.path.exists(f'{sys.argv[1]}/{k}_{s}.txt') for k in K)]
D = {s: [tuple(map(int, l.split())) for k in K for l in open(f'{sys.argv[1]}/{k}_{s}.txt')] for s in S}
# p d1 d2 best t1 t2 ; hits: d1 = text, d1 = the target's choice, both drafts = text
H = {'d1=text': lambda r: r[1] == r[4], 'd1=target': lambda r: r[1] == r[3], 'd1d2=text': lambda r: r[1] == r[4] and r[2] == r[5]}
for s in S: print(s, len(D[s]), ' '.join(f'{n} {100*sum(map(h, D[s]))/len(D[s]):.2f}' for n, h in H.items()))
for a, b in itertools.combinations(S, 2):
    assert [r[0] for r in D[a]] == [r[0] for r in D[b]]
    o = []
    for n, h in H.items():
        d = [h(y) - h(x) for x, y in zip(D[a], D[b])]; m = sum(d)/len(d); v = sum((x - m)**2 for x in d)/len(d)
        o.append(f'{n} {100*m:+.2f} +- {100*math.sqrt(v/len(d)):.2f}')
    print(a, '->', b, ' | '.join(o), f'| same d1 {100*sum(x[1] == y[1] for x, y in zip(D[a], D[b]))/len(D[a]):.1f}% same target {100*sum(x[3] == y[3] for x, y in zip(D[a], D[b]))/len(D[a]):.1f}%')
