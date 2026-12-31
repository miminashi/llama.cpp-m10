# usage: gen_ans.py PORT TEXT_FILE OUT ; 24 questions and greedy answers appended to one long text, one "token flag" line per token (flag 1 = answer)
import json, sys, urllib.request, re
port, src, out = sys.argv[1:4]
exec(re.search(r'^Q = \[.*?\]$', open('/home/llm/ru/acc.py').read(), re.S | re.M).group(0))
def post(path, d): return json.load(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}/{path}', json.dumps(d).encode(), {'Content-Type': 'application/json'}), timeout=3000))
def tok(s, first=False): return post('tokenize', dict(content=s, add_special=first, parse_special=True))['tokens']
seq = tok(open(src).read(), True); flag = [0]*len(seq)
for i, q in enumerate(Q):
    t = tok(f'\n\n### Question\n{q}\n\n### Answer\n'); seq += t; flag += [0]*len(t)
    r = post('completion', dict(prompt=seq, n_predict=384, temperature=0, cache_prompt=True, ignore_eos=True, return_tokens=True))
    a = r['tokens']; assert len(a) == 384, len(a); seq += a; flag += [1]*len(a)
    print(i, len(seq), r['timings']['prompt_n'], r['timings']['predicted_per_second'], repr(r['content'][:60]), flush=True)
    open(out, 'w').writelines(f'{x} {f}\n' for x, f in zip(seq, flag))
