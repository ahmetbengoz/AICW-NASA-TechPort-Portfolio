"""Check adaptive upper bounds against independent enumeration, including negative
quality multipliers and the cap-aware quality ceiling."""
import csv,itertools,math
from pathlib import Path
import numpy as np
from test_dual import convert
import global_check as gc
from heterogeneous import oracle,MODES
from hetero_dual import global_dual
from hetero_refine import refine,cap_slack,BoxDistrict
rows=[];err=[];cap_errors=[]
for i in range(64):
 s=gc.instance(70200+i,H=2 if i<48 else 3,P=4 if i<48 else 3,nrange=(3,6),pilot=120)
 s['L']=[s['L'][0]]*len(s['groups']);s['eps']=.20;s['ct']=.5;s['cf']=.5
 d=convert(s);H=d.H;q=np.array([.25,.5,.75][:H]);pr=np.array([0.,48/31-1,61/31-1][:H]);f=np.array([0.,.25,.5][:H]);Q=q@d.n
 ans=oracle(s,([1.]*H,q.tolist(),(pr+1).tolist(),f.tolist()))
 for j,mode in enumerate(MODES):
  v=d.z+(j==2)*(2*d.R-1)*d.beta[d.g]
  G=cap_slack(d,v);gmax=-math.inf
  for tup in itertools.combinations(range(d.J),d.k):
   X=np.array(tup);t=np.maximum(np.bincount(d.g[X],minlength=d.H)-d.q,0).sum()
   if t<=d.B:gmax=max(gmax,d.eps+(v[X].sum()-d.R@v)/d.k)
  assert G>=gmax-1e-10;cap_errors.append(G-gmax)
  prior=global_dual(d,q,pr,f,j,0.,iterations=10)
  U,n=refine(d,q,pr,f,j,0.,prior,budget=24)
  assert ans[j]-1e-8<=U<=prior+1e-8,(i,j,U,ans[j],prior)
  rows.append(dict(seed=70200+i,mode=mode,oracle=ans[j],coarse=prior,refined=U,calls=n,closed=abs(U-ans[j])<1e-4))
  if i<24:
   GG=max(1e-6,G+1e-10);kap=3/GG;mult=np.array([.15,-.2,.4,.1,.6]);hi=.85
   for h in range(H):
    gg,c=BoxDistrict(d,h,q[h],pr[h],f[h]).minimum_box(d,v,hi,Q,GG,kap,mult)
    x=c+gg@mult;I=np.flatnonzero(d.g==h);ref=I[d.R[I]==1];y=math.inf
    for nn in range(min(len(I),d.k)+1):
     t=max(0,nn-d.q[h])
     if t>d.B:continue
     for tup in itertools.combinations(I,nn):
      X=np.array(tup,int);rr=int(d.R[X].sum());oo=nn-rr;W=min(d.L,len(ref)-rr)+min(d.L,oo)
      aa=(W*d.n[h]/(d.k*d.T[h]))**2*(.5+1/d.n[h])
      E=(v[ref].sum()-v[X].sum())/d.k;A=d.ct*t+d.cf*(nn-d.X[X].sum())
      for m in (range(1,d.n[h]+1) if W else [0]):
       V=aa*(1/max(1,m)-1/d.n[h]);C=(hi*A+(hi*q[h]+pr[h])*m+f[h]*(m>0))/Q
       g=np.array([(E+kap*V)/GG,nn/d.k,t/max(1,d.B),E/GG,-E/GG])
       y=min(y,C+g@mult)
    assert abs(x-y)<1e-9,(x,y);err.append(abs(x-y))
with Path(__file__).with_name('refine_oracle.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
print('refined global tests',len(rows),'cap tests',len(cap_errors),'max slack excess',max(cap_errors),'local checks',len(err),'max error',max(err),'closures',sum(x['closed'] for x in rows))
