"""Single district-by-district DP over portfolio counts, quota movements and samples."""
import itertools as it, math, csv, time
from pathlib import Path
import numpy as np
import global_check as gc
from heterogeneous import prices,score,solve,MODES,TOL

def prune(labels):
    # cost, premium, variance, negative slack increment, selected ids, sample sizes
    # exact componentwise dominance in the numeric representation; no epsilon deletion.
    if not labels:return []
    labels.sort(key=lambda v:v[:4]);keep=[]; nums=np.empty((len(labels),3));j=0
    for l in labels:
        v=np.array(l[1:4]);
        if j and np.any(np.all(nums[:j]<=v,axis=1)):continue
        keep.append(l);nums[j]=v;j+=1
    return keep

def joint(d,pr,mode):
    k=len(d['R']);R=d['R'];X0=d['X0'];Q=sum(c*q*n for c,q,n in zip(pr[0],pr[1],d['n']));cal=mode=='calibrated'
    states={(0,0):[(0.,0.,0.,0.,frozenset(),())]};max_labels=1;expanded=0
    for h,profiles in enumerate(gc.profiles(d,d['score'])):
        I=set(d['groups'][h]);nh=d['n'][h];c,q,a,f=(v[h] for v in pr);local={}
        for X,x,t,A,_ in profiles:
            if x>k or t>d['B']:continue
            plus=len((R& I)-X);minus=len(X-R);w=(min(d['L'][h],plus)+min(d['L'][h],minus))*nh/(k*d['T'][h]);e=(sum(d['score'][i] for i in R&I)-sum(d['score'][i] for i in X))/k
            if cal:e+=d['beta'][h]*(plus+minus)/k
            for m in (range(1,nh+1) if w else (0,)):
                C=A+c*q*m;P=c*(a-1)*m+f*bool(m);V=w*w*(.5+1/nh)*(1/m-1/nh) if m else 0.
                if C+P<Q+TOL:local.setdefault((x,t),[]).append((C,P,V,e,X,(m,)))
        local={key:prune(v) for key,v in local.items()};new={}
        for (x,t),v in states.items():
            for (xx,tt),w in local.items():
                nx=x+xx;nt=t+tt
                if nx>k or nt>d['B'] or nx+sum(len(I) for I in d['groups'][h+1:])<k:continue
                out=new.setdefault((nx,nt),[])
                for C,P,V,e,X,m in v:
                    for D,F,W,g,Y,n in w:
                        if C+D+P+F>=Q+TOL:continue
                        out.append((C+D,P+F,V+W,e+g,X|Y,m+n));expanded+=1
        states={key:prune(v) for key,v in new.items()};max_labels=max(max_labels,sum(map(len,states.values())))
    best=(0.,None)
    for (x,t),labels in states.items():
        if x!=k:continue
        for C,P,V,e,X,m in labels:
            s=score(mode,d['eps']-e,V,Q-C,P)
            if s>best[0]+TOL:best=(s,(X,m))
    return best,max_labels,expanded

def main():
    rows=[];st=time.perf_counter()
    for seed in range(65200,65236):
        H=2 if seed<65224 else 3;P=4 if H==2 else 5;d=gc.instance(seed,H=H,P=P,nrange=(5,9),pilot=100);d['eps']=.2;d['ct']=.8;d['cf']=.6
        for case in ['mixed','setup']:
            pr=prices(d,case);ref,_,_=solve(d,pr)
            for i,mode in enumerate(MODES):
                a,t,n=joint(d,pr,mode);assert abs(a[0]-ref[i][0])<1e-8,(seed,case,mode,a,ref[i]);rows.append(dict(seed=seed,projects=H*P,case=case,mode=mode,score=a[0],independent_profile_frontier=ref[i][0],max_labels=t,expanded=n))
    p=Path(__file__).with_name('joint_dp_results.csv')
    with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print('joint DP comparisons',len(rows),'max error',max(abs(x['score']-x['independent_profile_frontier']) for x in rows),'max live',max(x['max_labels'] for x in rows),'elapsed',time.perf_counter()-st)
if __name__=='__main__':main()
