#!/usr/bin/env python3
# usage: ana.py DIR ... ; per run: prompt t/s, generation t/s, acceptance, ms per draft + verify round; means per name
import json, sys, glob, os, re, collections
for d in sys.argv[1:]:
    g = collections.defaultdict(list)
    for f in sorted(glob.glob(d + '/*.json')):
        m = re.match(r'(.+)_(code|prose)(\d+)_r(\d+)', os.path.basename(f)); t = json.load(open(f))['timings']
        dn = t.get('draft_n', 0); acc = t.get('draft_n_accepted', 0)
        rounds = t['predicted_n'] - acc
        g[m[1], int(m[3])].append((m[2], t['prompt_per_second'], t['predicted_per_second'], acc / dn if dn else 0, t['predicted_ms'] / rounds))
    for (n, dep), v in sorted(g.items(), key=lambda x: (x[0][1], x[0][0])):
        mean = lambda i: sum(x[i] for x in v) / len(v)
        print(f'{d} ctx {dep:2}k {n:8} runs {len(v)} pp {mean(1):6.1f} gen {mean(2):6.2f} acc {mean(3):.4f} ms/round {mean(4):6.2f}  | ' + ' '.join(f'{k}:{x:.1f}/{a:.3f}/{r:.1f}' for k, _, x, a, r in v))
