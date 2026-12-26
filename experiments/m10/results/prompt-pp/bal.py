import collections
for f in ('bench','wiki'):
    L=[l.split() for l in open(f'/tmp/claude-1000/s/571081102549/scratchpad/tiles_{f}.txt')][-320:]
    res=collections.defaultdict(float)
    for la in range(40):
        c=[0]*256
        for l in L[la*8:la*8+8]:
            d=int(l[1])
            for x in l[2:]:
                a,b=x.split(':'); c[d*32+int(a)]+=int(b)
        g=[sum(c[i*32:i*32+32]) for i in range(8)]
        res['now']+=max(g)
        res['pairs contiguous 64']+=max((g[i]+g[i+1])/2 for i in range(0,8,2))
        gi=[sum(c[i::4]) for i in range(4)]; res['pairs interleaved']+=max(x/2 for x in gi)
        # ring: optimum = max over arcs of k groups load/(k+1), and avg
        m=512
        for s in range(8):
            for k in range(1,7): m=max(m,sum(g[(s+i)%8] for i in range(k))/(k+1))
        res['ring']+=m
        res['max single expert']+=max(c)
    print(f,{k:round(v/40) for k,v in res.items()})
