# usage: fp_show.py DIR N ; accuracy over the first N steps of every run
import glob,sys
for f in sorted(glob.glob(sys.argv[1]+'/*.txt')):
    R=[tuple(map(int,l.split())) for l in open(f)][:int(sys.argv[2])]; n=len(R)
    print(f'{f:28s} n={n} tgt=text {100*sum(r[3]==r[4] for r in R)/n:.1f} d1=text {100*sum(r[1]==r[4] for r in R)/n:.1f} d1=tgt {100*sum(r[1]==r[3] for r in R)/n:.1f} first tokens {[r[4] for r in R[:4]]}')
