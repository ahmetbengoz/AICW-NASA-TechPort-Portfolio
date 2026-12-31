"""Independent enumeration check for partial cancellation + access premium.
Uses the preserved synthetic population generator and exact class-reduced solver.
No archive experiment is claimed. Python standard library only.
"""
import csv, itertools as it, math
from pathlib import Path
from supplied import global_check as gc
MODES=['fixed','scenario','calibrated']

def direct_value(mode,A,M,V,e,b,N,eps,q,a):
    D=q*(N-M)-A; P=(a-1)*M
    if mode=='fixed':
        if e>eps+1e-10 or math.sqrt(gc.LOG*max(0,V))>gc.RHO*max(eps-e,0)+1e-10:return 0.
        return max(0,D-P)
    g=eps-e-(b if mode=='calibrated' else 0)
    if D<=0:return 0.
    r=math.sqrt(gc.LOG*max(0,V))
    if V<=1e-15:p=float(g>=-1e-10)
    elif g>r:p=-math.expm1(-(g-r)**2/V)
    else:p=0.
    return max(0,p*D-P)

def enumerate_direct(d,q,a):
    ans=[0.]*3; R=d['R']; X0=d['X0']; k=len(R); N=sum(d['n'])
    for X in map(frozenset,it.combinations(d['score'],k)):
        t=0; widths=[]; b=0.; r=len(X-X0)
        for h,ids in enumerate(d['groups']):
            I=set(ids); t+=max(0,len(X&I)-len(X0&I))
            pos=len((R-X)&I); neg=len((X-R)&I)
            widths.append((min(d['L'][h],pos)+min(d['L'][h],neg))*d['n'][h]/(k*d['T'][h]))
            b+=d['beta'][h]*(pos+neg)/k
        if t>d['B']:continue
        A=t*d['ct']+r*d['cf']; e=(sum(d['score'][i] for i in R)-sum(d['score'][i] for i in X))/k
        for m in it.product(*(range(1,n+1) if w else (0,) for w,n in zip(widths,d['n']))):
            M=sum(m); V=sum(w*w*(.5+1/n)*(1/s-1/n) for w,n,s in zip(widths,d['n'],m) if w)
            for j,mode in enumerate(MODES):ans[j]=max(ans[j],direct_value(mode,A,M,V,e,b,N,d['eps'],q,a))
    return ans

def solve_scaled(d,mode,q,a):
    if q==0:return 0.,None
    dd=dict(d,ct=d['ct']/q,cf=d['cf']/q,a=1+(a-1)/q)
    res,_,_=gc.solve(dd,mode)
    return q*res[0],res[1]

def main():
    rows=[]; settings=[(0.,1.),(.1,1.),(.25,1.5),(.5,2.),(1.,1.)]
    for seed in range(64000,64040):
        d=gc.instance(seed)
        for q,a in settings:
            ref=enumerate_direct(d,q,a)
            F,_=gc.complete(d); N=sum(d['n']); Astar=F-N
            for mode,target in zip(MODES,ref):
                z,plan=solve_scaled(d,mode,q,a)
                assert abs(z-target)<1e-8,(seed,q,a,mode,z,target)
                A=M=0; ok=err=False; saving=0.
                if plan is not None:
                    X,m=plan; t,r,e,w,b=gc.metrics(X,d,d['score']); A=d['ct']*t+d['cf']*r; M=sum(m)
                    _,ok,err=gc.run_plan((z,plan),d,F)
                    saving=(q*(N-M)-A+Astar if ok else 0)-(a-1)*M
                    assert z<=q*(N-M)-A-(a-1)*M+1e-8
                rows.append(dict(seed=seed,q=q,price=a,mode=mode,scaled_score=z,oracle=target,attempt=plan is not None,early=ok,error=err,realised_saving=saving,M=M,action=A))
    p=Path(__file__).with_name('cancellation_results.csv')
    with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print('matched',len(rows),'max_error',max(abs(r['scaled_score']-r['oracle']) for r in rows))
    for q,a in settings:
        rr=[r for r in rows if r['q']==q and r['price']==a];print(q,a,len(rr),sum(r['attempt'] for r in rr),sum(r['early'] for r in rr),sum(r['error'] for r in rr))
if __name__=='__main__':main()
