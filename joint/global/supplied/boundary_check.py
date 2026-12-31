"""Exact conditional false-approval probabilities for multiple binary strata."""
from math import comb,log,sqrt
from itertools import product
from pathlib import Path
import csv
ALPHA=.05

def pmf(n,K,m):
    return [(x,comb(K,x)*comb(n-K,m-x)/comb(n,m)) for x in range(max(0,m-n+K),min(m,K)+1)]

def exact(n,K,m,w,eps,refined):
    V=sum(wh**2*(1/mh-1/nh)*((1+2/nh)/2 if refined else 1) for nh,mh,wh in zip(n,m,w)); radius=sqrt(log(1/ALPHA)*V)
    return sum(__import__('math').prod(p for x,p in z) for z in product(*(pmf(nh,kh,mh) for nh,kh,mh in zip(n,K,m))) if sum(wh*x/mh for wh,(x,p),mh in zip(w,z,m))+radius <= eps+1e-12)
rows=[]
for n in [(20,30),(30,50),(20,30,40)]:
    H=len(n)
    for pattern in [(0.2,0.5,0.8),(0.5,0.5,0.5),(0.8,0.2,0.5)]:
        K=tuple(round(a*b) for a,b in zip(n,pattern)); w=tuple((h+1)/sum(range(1,H+1)) for h in range(H)); loss=sum(a*b/c for a,b,c in zip(w,K,n))
        for f in [.25,.5,.75,.9,1]:
            m=tuple(max(1,round(f*x)) for x in n)
            for diff in [.001,.01]:
                eps=loss-diff
                rows.append(dict(n=str(n),K=str(K),m=str(m),w=str(w),eps=eps,loss=loss,basic=exact(n,K,m,w,eps,False),refined=exact(n,K,m,w,eps,True)))
path=Path(__file__).with_name('boundary_results.csv');
with path.open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
print(len(rows),max(r['basic'] for r in rows),max(r['refined'] for r in rows))
