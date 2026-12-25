#!/bin/bash
# usage: server.sh BUILD OUT ; replicas on: long prompt, MTP, 2 parallel requests, slot save / restore, shift-free continuation
set -u
B=$1/bin; OUT=$2; mkdir -p $OUT/slots; G=${G:-0,2,3,4,6,12,13,14}
export NCCL_PROTO=LL NCCL_DEBUG=ERROR GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1 CUDA_VISIBLE_DEVICES=$G
M=$HOME/models/bench/Qwen3.6-35B-A3B-MTP-UD-Q4_K_XL.gguf
$B/llama-server -m $M -ngl 99 -sm tensor -fa on -c 40960 -np 2 --port 8099 --slot-save-path $OUT/slots/ --no-warmup ${MTP:---spec-type draft-mtp --spec-draft-n-max 2} > $OUT/server.log 2>&1 &
P=$!; trap "kill $P" EXIT
for i in $(seq 200); do curl -s localhost:8099/health | grep -q ok && break; sleep 2; done
python3 -I - $OUT <<'PY'
import json,sys,urllib.request as u,concurrent.futures as cf,os
out=sys.argv[1]
def post(p,d):
    r=u.Request('http://localhost:8099'+p,json.dumps(d).encode(),{'Content-Type':'application/json'}); return json.load(u.urlopen(r,timeout=900))
text=open(os.path.expanduser('~/data/wikitext-2-raw/wiki.test.raw')).read()
def gen(prompt,slot,n=96,cache=True):
    r=post('/completion',dict(prompt=prompt,n_predict=n,temperature=0,id_slot=slot,cache_prompt=cache))
    t=r['timings']; return r['content'],dict(n=t['prompt_n'],pp=round(t['prompt_per_second'],1),tg=round(t['predicted_per_second'],2),acc=t.get('draft_n_accepted'),dn=t.get('draft_n'))
P1=text[:45000]+'\n\nQuestion: name three topics of the text above.\nAnswer:'
P2=text[60000:90000]+'\n\nQuestion: name three topics of the text above.\nAnswer:'
a,t=gen(P1,0); print('long',t,repr(a[:150]))
print('save',post('/slots/0?action=save',dict(filename='s0.bin')).get('n_saved'))
a2,t=gen(P1,0); print('cached same',a2==a,t)
post('/slots/0?action=erase',{})
print('restore',post('/slots/0?action=restore',dict(filename='s0.bin')).get('n_restored'))
b,t=gen(P1,0); print('restored same',b==a,t)
post('/slots/1?action=restore',dict(filename='s0.bin')); b,t=gen(P1,1); print('restored in slot 1 same',b==a,t)
c,t=gen(P2,1,cache=False); print('P2 alone',t,repr(c[:150]))
with cf.ThreadPoolExecutor(2) as ex:
    f=[ex.submit(gen,P1,0,96,False),ex.submit(gen,P2,1,96,False)]
    (d,t1),(e,t2)=[x.result() for x in f]
print('parallel same',d==a,e==c,t1,t2,repr(d[:150]),repr(e[:150]))
PY
