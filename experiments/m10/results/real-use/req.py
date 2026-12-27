# usage: req.py PROMPT_FILE OUT_JSON LABEL... ; one uncached request, prints prompt t/s, generation t/s and draft acceptance
import json, sys, os, urllib.request
req = dict(prompt=open(sys.argv[1]).read(), n_predict=int(os.environ.get('NP', 512)), temperature=0, cache_prompt=False)
r = json.load(urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:8099/completion', json.dumps(req).encode(), {'Content-Type': 'application/json'}), timeout=1800))
r.pop('prompt', None)
json.dump(r, open(sys.argv[2], 'w'))
t = r['timings']; dn = t.get('draft_n', 0)
print(*sys.argv[3:], 'n', t['prompt_n'], 'pp', round(t['prompt_per_second'], 1), 'gen', t['predicted_n'], round(t['predicted_per_second'], 2), 'acc', round(t.get('draft_n_accepted', 0) / dn, 4) if dn else '-', r.get('stop_type'))
