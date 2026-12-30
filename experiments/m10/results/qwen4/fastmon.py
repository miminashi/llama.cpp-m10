# fastmon.py OUT ; every 1 s until no chain runs: core and clock of the busiest llama-server threads, package temperature,
# CPU time of other programs, and the clocks, power and link state of the GPUs (one nvidia-smi process)
import glob,os,subprocess,sys,threading,time
G="0,2,3,4,6,12,13,14"; gpu={}
def rd(p):
    try: return open(p).read()
    except OSError: return ""
def nv():
    c=subprocess.Popen(["nvidia-smi","-i",G,"-l","2","--query-gpu=index,clocks.sm,clocks.mem,power.draw,pstate,pcie.link.gen.current,clocks_throttle_reasons.active","--format=csv,noheader,nounits"],stdout=subprocess.PIPE,text=True)
    global child; child=c
    for l in c.stdout:
        f=l.strip().split(", "); gpu[f[0]]="%s/%s/%.0f/%s/g%s/%s"%(f[1],f[2],float(f[3]),f[4],f[5],f[6].lstrip("0x") or "0")
def procs():
    r={}
    for p in glob.glob("/proc/[0-9]*/stat"):
        s=rd(p)
        if s: n=s[s.find("(")+1:s.rfind(")")]; f=s[s.rfind(")")+2:].split(); r[int(p.split("/")[2])]=(n,int(f[11])+int(f[12]))
    return r
def threads(pid):
    r={}
    for p in glob.glob("/proc/%d/task/*/stat"%pid):
        s=rd(p)
        if s: f=s[s.rfind(")")+2:].split(); r[p]=(int(f[11])+int(f[12]),int(f[36]))
    return r
threading.Thread(target=nv,daemon=True).start()
o=open(sys.argv[1],"w"); P=procs(); T={}
while subprocess.run(["pgrep","-f","^bash chain"],stdout=subprocess.DEVNULL).returncode==0:
    time.sleep(1); N=procs(); sv=[p for p,(n,_) in N.items() if n.startswith("llama-server")]
    t=threads(sv[0]) if sv else {}
    top=sorted(((v[0]-T.get(k,(0,0))[0],v[1]) for k,v in t.items() if k in T),reverse=True)[:3]
    oth=sorted(((c-P[p][1],n) for p,(n,c) in N.items() if p in P and p not in sv and c-P[p][1]>4),reverse=True)[:4]
    mx=max(int(rd(f) or 0) for f in glob.glob("/sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq"))//1000
    tz=[int(rd(f) or 0)//1000 for f in glob.glob("/sys/class/hwmon/hwmon*/temp1_input")]
    print(time.strftime("%H:%M:%S"),"max",mx,"thr"," ".join("%d%%@c%d:%s"%(d,c,rd("/sys/devices/system/cpu/cpu%d/cpufreq/scaling_cur_freq"%c).strip()[:-3]) for d,c in top),"| t",tz,"| oth",oth,"|"," ".join(k+":"+v for k,v in sorted(gpu.items(),key=lambda x:int(x[0]))),file=o,flush=True)
    P,T=N,t
child.terminate()
