import csv,math,time,warnings
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import global_check as gc
from heterogeneous import oracle,MODES
from hetero_dual import District,global_dual
from itertools import combinations
warnings.filterwarnings('ignore',message='Unrecognized options detected')
def convert(s):
 H=len(s['groups']);J=len(s['score']);g=np.empty(J,int)
 for h,I in enumerate(s['groups']):g[I]=h
 R=np.array([int(i in s['R']) for i in range(J)]);X=np.array([int(i in s['X0']) for i in range(J)]);q=np.bincount(g,weights=X,minlength=H).astype(int)
 return NS(g=g,R=R,X=X,H=H,J=J,n=np.array(s['n']),T=np.array(s['T']),L=s['L'][0],k=int(R.sum()),q=q,B=s['B'],z=np.array([s['score'][i] for i in range(J)]),beta=np.array(s['beta']),ct=s['ct'],cf=s['cf'],eps=s['eps'])
def direct_local(d,h,q,pr,f,v,hi,Q,G,kap,mult):
 I=np.flatnonzero(d.g==h);best=math.inf;lam,gam,eta=mult
 for count in range(min(len(I),d.k)+1):
  t=max(0,count-d.q[h]);
  if t>d.B:continue
  for X in combinations(I,count):
   X=np.array(X,int);R=I[d.R[I]==1];r=int(d.R[X].sum());o=count-r
   W=min(d.L,len(R)-r)+min(d.L,o);a=(W*d.n[h]/(d.k*d.T[h]))**2*(.5+1/d.n[h]);E=(v[R].sum()-v[X].sum())/d.k;A=d.ct*t+d.cf*(count-d.X[X].sum())
   for m in (range(1,d.n[h]+1) if W else [0]):
    V=a*(1/max(1,m)-1/d.n[h]);c=(hi*A+(hi*q+pr)*m+f*(m>0))/Q
    val=c+lam*(E+kap*V)/G+gam*count/d.k+eta*t/max(1,d.B);best=min(best,val)
 return best
rows=[];local_error=[];t0=time.perf_counter()
for i in range(64):
 s=gc.instance(70100+i,H=2 if i<48 else 3,P=4 if i<48 else 3,nrange=(3,6),pilot=120)
 s['L']=[s['L'][0]]*len(s['groups']);s['eps']=.20;s['ct']=.5;s['cf']=.5
 d=convert(s);H=d.H;q=np.array([.25,.5,.75][:H]);pr=np.array([0.,48/31-1,61/31-1][:H]);f=np.array([0.,.25,.5][:H]);Q=q@d.n
 ans=oracle(s,([1.]*H,q.tolist(),(pr+1).tolist(),f.tolist()))
 for j,mode in enumerate(MODES):
  U=global_dual(d,q,pr,f,j,0.,iterations=10);assert U>=ans[j]-1e-8,(i,mode,U,ans[j]);rows.append(dict(seed=70100+i,mode=mode,oracle=ans[j],upper=U,relative_gap=(U-ans[j])/max(1e-12,U),closed=abs(U-ans[j])<1e-4))
  if i<24:
   v=d.z+(j==2)*(2*d.R-1)*d.beta[d.g];G=max(1e-6,d.eps+(np.sort(v)[-d.k:].sum()-d.R@v)/d.k+1e-10);kap=3/G;mult=np.array([.35,-.2,.4]);hi=.85
   for h in range(H):
    x=District(d,h,q[h],pr[h],f[h]).minimum(d,v,hi,Q,G,kap,mult)[0];y=direct_local(d,h,q[h],pr[h],f[h],v,hi,Q,G,kap,mult);assert abs(x-y)<1e-9,(x,y);local_error.append(abs(x-y))
p=Path(__file__).parent/'dual_oracle.csv'
with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
print('full-space tests',len(rows),'local minimisation tests',len(local_error),'max local error',max(local_error),'closures',sum(x['closed'] for x in rows),'runtime',time.perf_counter()-t0,flush=True)
