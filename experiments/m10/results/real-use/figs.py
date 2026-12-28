#!/usr/bin/env python3
# usage: figs.py OUT_DIR ; mechanism figures (ja, en)
import sys
O=sys.argv[1]
B,OR,G,T='#2f6fb5','#c8641b','#59626f','#1d2430'
class S:
    def __init__(s,w,h,title):
        s.o=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" font-family="\'Noto Sans CJK JP\',\'Hiragino Sans\',\'Yu Gothic\',Meiryo,sans-serif" role="img"><title>{title}</title><defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" fill="{G}"/></marker></defs><rect width="{w}" height="{h}" fill="#ffffff"/>']
    def t(s,x,y,m,sz=13,c=T,a='start',b=False): s.o.append(f'<text x="{x}" y="{y}" font-size="{sz}" fill="{c}" text-anchor="{a}"'+(' font-weight="700"' if b else '')+f'>{m.replace("&","&amp;").replace("<","&lt;").replace(">","&gt;")}</text>')
    def r(s,x,y,w,h,f='#ffffff',k=B,d=''): s.o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="4" fill="{f}" stroke="{k}" stroke-width="1.5"'+(f' stroke-dasharray="{d}"' if d else '')+'/>')
    def a(s,x1,y1,x2,y2): s.o.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{G}" stroke-width="1.8" marker-end="url(#a)"/>')
    def save(s,n): open(f'{O}/{n}.svg','w').write('\n'.join(s.o)+'</svg>\n')

def two_phase(L):
    e=L=='en'; s=S(840,470,'Two-phase flat AllReduce' if e else '2 段の flat 集計')
    s.t(20,26,'Before' if e else '変更前',16,b=True)
    s.t(88,26,'every GPU reads the values of all 8 GPUs (3 tokens: 24 KB x 8 = 192 KB per GPU)' if e else '全 GPU が、8 枚分の値を全部読んで足す (3 token では 24 KB x 8 = 1 枚あたり 192 KB)',13,G)
    for i in range(8):
        s.r(20+i*66,44,60,30,'#fbeee3',OR); s.t(50+i*66,64,f'{"slot" if e else "枠"} {i}',12,a='middle')
    s.a(552,59,590,59); s.r(596,40,224,38); s.t(708,64,'each GPU: read 8, add' if e else '各 GPU: 8 枠を読んで足す',13,a='middle')
    s.t(20,122,'After' if e else '変更後',16,b=True)
    s.t(88,122,'each GPU adds only its own 1/8, then all read the finished sums (24 + 24 = 48 KB per GPU)' if e else '各 GPU は担当の 1/8 だけを足し、全員ができた合計を読む (24 + 24 = 1 枚あたり 48 KB)',13,G)
    s.t(20,152,'Phase 1: write own values, then add one column' if e else '1 段目: 自分の値を書き、担当の列だけを足す',13,b=True)
    for g in range(8):
        s.t(76,177+g*20,f'{"slot" if e else "枠"} {g}',11,G,'end')
        for c in range(8): s.r(84+c*42,164+g*20,38,16,B if c==2 else '#fbeee3',B if c==2 else OR)
    s.t(84+2*42+19,343,'GPU 2',12,B,'middle',True)
    s.a(434,244,486,244)
    s.t(500,152,'Phase 2: read all sums' if e else '2 段目: 合計を全部読む',13,b=True)
    for c in range(8): s.r(500+c*40,232,36,24,B if c==2 else '#e6eef7',B)
    s.t(660,222,'sums in host memory (one part from each GPU)' if e else 'ホストメモリの合計 (各 GPU が 1 区間ずつ書く)',12,G,'middle')
    s.a(660,262,660,290); s.r(500,296,316,34); s.t(658,318,'all 8 GPUs read the same sums' if e else '8 枚とも同じ合計を読む',13,a='middle')
    s.t(20,382,'Microbench, 8 GPUs (orange: before, blue: after)' if e else '単体の計測 (8 GPU、橙: 変更前、青: 変更後)',13,b=True)
    for k,(n,x,y) in enumerate((('1 token (8 KB)',30.2,27.5),('3 token (24 KB)',65.8,43.3),('8 token (64 KB)',155.9,77.1))):
        s.t(20+k*272,406,n,12,G); 
        s.r(20+k*272,414,x*1.1,14,'#fbeee3',OR); s.t(26+k*272+x*1.1,426,f'{x:.0f} us',12)
        s.r(20+k*272,434,y*1.1,14,B,B); s.t(26+k*272+y*1.1,446,f'{y:.0f} us',12)
    s.save('r2_two_phase'+('_en' if e else ''))

def prefill(L):
    e=L=='en'; s=S(840,360,'MTP block while reading a prompt' if e else 'プロンプトを読む間の MTP の層')
    steps=(['token + hidden\nstate','K and V','attention','MoE','output'] if e else ['token と\n隠れ状態','K と V','attention','MoE','出力'])
    for y,after in ((60,False),(216,True)):
        s.t(20,y-34,('After' if e else '変更後') if after else ('Before' if e else '変更前'),16,b=True)
        s.t(88,y-34,(('stop after K and V: only the cache is used later' if e else 'K と V をキャッシュに書いたら終わる (後で使うのはこれだけ)') if after else ('the whole layer runs, but nobody uses its output' if e else '層を最後まで計算するが、出力は誰も使わない')),13,G)
        for i,n in enumerate(steps):
            x=20+i*164; off=after and i>=2
            s.r(x,y-10,136,48,'#ffffff' if off else ('#e6eef7' if i<2 else '#fbeee3'),'#b8bec7' if off else (B if i<2 else OR),'5 4' if off else '')
            p=n.split('\n')
            for j,q in enumerate(p): s.t(x+68,y+19-8*(len(p)-1)+16*j,q,13,'#9aa1ab' if off else T,'middle')
            if i<4 and not (after and i>=1): s.a(x+138,y+14,x+162,y+14)
        s.a(252,y+40,252,y+62); s.r(184,y+66,136,26,B,B); s.t(252,y+84,'KV cache' if e else 'KV キャッシュ',13,'#ffffff','middle')
    s.t(20,340,'In a long prompt no output row is needed. The full layer still runs for the draft tokens.' if e else 'プロンプトの途中では出力の行が要らない。下書きのときは、これまでどおり層全体を計算する。',13,G)
    s.save('r3_prefill'+('_en' if e else ''))

def mtp_round(L,before,after):
    # (draft 1, draft 2, verify, catch-up) in ms
    e=L=='en'; s=S(840,300,'One MTP round' if e else 'MTP の 1 周'); k=780/before[-1]
    names=['draft 1','draft 2','verify 3 tokens and sample','catch-up'] if e else ['下書き 1','下書き 2','3 token の検証とサンプリング','追いつき']
    for y,v,w in ((58,before,False),(170,after,True)):
        s.t(20,y-14,('After' if e else '変更後') if w else ('Before' if e else '変更前'),16,b=True)
        s.t(88,y-14,f'{v[-1]:.1f} ms',13,G); x=20
        for n,d,c in zip(names,v[:-1],('#e6eef7','#e6eef7','#fbeee3','#f3d9d9')):
            if d<=0: continue
            s.r(x,y,d*k,44,c,OR if c=='#fbeee3' else B); 
            s.t(x+d*k/2,y+(26 if d*k>60 else 62),n if d*k>60 else f'{n} ({d:.1f})',12 if d*k>60 else 11,a='middle')
            if d*k>60: s.t(x+d*k/2,y+41,f'{d:.1f} ms',11,G,'middle')
            x+=d*k
    s.save('r1_round'+('_en' if e else ''))
if __name__=='__main__':
    for L in ('ja','en'):
        two_phase(L); prefill(L)
        if len(sys.argv)>2: mtp_round(L,*[tuple(map(float,a.split(','))) for a in sys.argv[2:4]])
