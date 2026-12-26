import json,urllib.request,sys
W=open('/home/llm/data/wikitext-2-raw/wiki.test.raw').read()
P=[('fox','The quick brown fox '*600),('fox2',('The quick brown fox '*600).strip()),('w1',W[:9000]),('w2',W[50000:58000]),('w3',W[200000:203000]),('w4',W[400000:401200])]
for n,p in P:
    d=json.dumps({'prompt':p,'n_predict':24,'temperature':0,'n_probs':4,'cache_prompt':False}).encode()
    r=json.load(urllib.request.urlopen(urllib.request.Request('http://localhost:8099/completion',d,{'Content-Type':'application/json'}),timeout=200))
    c=r['completion_probabilities']
    print(n,r['timings']['prompt_n'],r['tokens_predicted'],r['stop_type'],[(t['token'],round(t['logprob'],3)) for t in c[0]['top_logprobs']] if c else None,repr(r['content'][:70]))
