"""On the VM: word errors through local_ai.py's own Parakeet class: tdt.py N DIR..."""
import sys; sys.path[:0]=['r2/deploy/bin','.']
import local_ai as L, time
from asr import load,N,dist,level
n=int(sys.argv[1]); sets={"far":load("data/sdm.parquet",n),"read":load("data/other.parquet",n//2)}
for d in sys.argv[2:]:
    m=L.Parakeet(d); r=[]
    for a,s in sets.items():
        e=w=0
        for x,ref in s:
            if len(x)>15.5*16000: continue
            h=N(m(level(x))).split(); q=N(ref).split(); e+=dist(q,h); w+=len(q)
        r.append(f"{a}: {100*e/w:.1f}%")
    print(d,*r,flush=True)
