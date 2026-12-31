"""Direct mixed-integer second-order cone formulation, solved using HiGHS MILP
outer-approximation cuts in H-dimensional uncertainty space. Risk scores use a
probability interval branch-and-bound. No four-class or sample-prefix routine
is used in the direct solver. A known feasible menu score may seed large runs.
"""
import time,math,heapq,csv
from pathlib import Path
import numpy as np
from scipy.optimize import milp, LinearConstraint
from scipy.sparse import coo_matrix,csr_matrix,vstack
import global_check as gc
from conic_base import Model
LOG=math.log(20);tol=1e-7
class ConeModel(Model):
 def __init__(self,d,mode):
  super().__init__(d,mode);j=np.flatnonzero(self.state_h>=0);self.Q=coo_matrix((np.sqrt(np.maximum(0,self.V[j])),(self.state_h[j],j)),shape=(self.H,self.nvar)).tocsr();self.directions=[v for v in np.eye(self.H)]+[np.ones(self.H)/math.sqrt(self.H)]
  self.base=vstack([self.C,csr_matrix(self.g.reshape(1,-1)),csr_matrix((self.A+d['a']*self.M).reshape(1,-1))],format='csc');self.base_lo=np.r_[self.lb,-self.offset,-np.inf];self.base_hi=np.r_[self.hi,np.inf,self.N]
 def subproblem(self,p0,p1,deadline,cutlimit=100):
  a=self.d['a'];theta=2*math.sqrt(LOG) if self.mode=='fixed' else math.sqrt(LOG)+math.sqrt(-math.log1p(-p0));c=p1*self.A+(p1+a-1)*self.M;upper=p1*self.N;lower=0.;calls=0;timed=0
  while calls<cutlimit and time.perf_counter()<deadline:
   D=np.stack(self.directions);cut=theta*(csr_matrix(D)@self.Q)-csr_matrix(np.tile(self.g,(len(D),1)))
   # Scale the small coefficients, preserve the exact cone in integer space.
   mat=vstack([self.base,1e3*cut],format='csc');b_lo=np.r_[self.base_lo,np.full(len(D),-np.inf)];b_hi=np.r_[self.base_hi,np.full(len(D),1e3*self.offset)]
   res=milp(c,integrality=self.int,bounds=self.bounds,constraints=LinearConstraint(mat,b_lo,b_hi),options={'time_limit':max(.03,min(5.,deadline-time.perf_counter())),'mip_rel_gap':0.});calls+=1;timed+=int(res.status==1)
   if res.status==2:return lower,0.,calls,timed,True
   db=getattr(res,'mip_dual_bound',None)
   if db is not None and np.isfinite(db):upper=min(upper,max(0.,p1*self.N-db))
   if res.x is None:return lower,upper,calls,timed,False
   x=np.rint(res.x);cv=self.C@x
   if not (np.all(cv>=self.lb-1e-8) and np.all(cv<=self.hi+1e-8) and np.all(x>=0) and np.all(x<=self.bounds.ub+1e-8)):return lower,upper,calls,timed,False
   g=self.offset+float(self.g@x);eta=self.Q@x;V=float(eta@eta);nv=math.sqrt(V);A=float(self.A@x);M=float(self.M@x);r=math.sqrt(LOG*V)
   p=float(g>=-1e-10 and r<=.5*max(g,0)+1e-10) if self.mode=='fixed' else (float(g>=-1e-10) if V<=1e-15 else (-math.expm1(-(g-r)**2/V) if g>r else 0.))
   lower=max(lower,0.,p*(self.N-A-M)-(a-1)*M)
   # Candidate may be feasible for the original problem outside this probability interval;
   # it remains a valid global lower bound, never a node-specific lower bound.
   if theta*nv<=g+1e-9:return lower,upper,calls,timed,res.status==0
   if nv<=1e-15:return lower,upper,calls,timed,False
   direction=eta/nv
   if any(np.max(np.abs(direction-v))<1e-10 for v in self.directions):return lower,upper,calls,timed,False
   self.directions.append(direction)
  return lower,upper,calls,timed,False
 def solve_conic(self,seconds=8.,nodes=80,seed_lower=0.,abstol=1e-5):
  st=time.perf_counter();deadline=st+seconds;inc=seed_lower;ind=0.;calls=timed=count=0;uid=0;Q=[(-self.N,0,1. if self.mode=='fixed' else 0.,1.)];tol_upper=inc
  while Q and count<nodes and time.perf_counter()<deadline:
   neg,_,p0,p1=heapq.heappop(Q);prior=-neg
   if prior<=inc+abstol:tol_upper=max(tol_upper,prior);continue
   if self.mode!='fixed':p0=max(p0,inc/self.N)
   if p0>=p1-1e-15 and self.mode!='fixed':tol_upper=max(tol_upper,min(prior,p1*self.N));continue
   lo,up,n,t,done=self.subproblem(p0,p1,deadline);count+=1;calls+=n;timed+=t;ind=max(ind,lo);inc=max(inc,lo);up=min(prior,up)
   if up<=inc+abstol:tol_upper=max(tol_upper,up);continue
   if self.mode=='fixed' or p1-p0<1e-13 or not done:
    uid+=1;heapq.heappush(Q,(-up,uid,p0,p1));break
   mid=(p0+p1)/2
   for l,h in [(p0,mid),(mid,p1)]:
    uid+=1;heapq.heappush(Q,(-min(up,h*self.N),uid,l,h))
  return ind,max(inc,tol_upper,-Q[0][0] if Q else 0.),calls,timed,count,len(self.directions),time.perf_counter()-st

def main(tiers=('small','medium','large')):
 rows=[];specs=[('small',71000+i,2,5,(7,12),10) for i in range(4)]+[('medium',72000+i,3,7,(15,30),24) for i in range(3)]+[('large',73000,6,12,(30,60),60),('large',74000,10,12,(35,60),60)]
 for tier,seed,H,P,nrange,pilot in specs:
  if tier not in tiers:continue
  d=gc.instance(seed,H=H,P=P,nrange=nrange,pilot=pilot)
  if tier=='large':d.update(ct=2.,cf=1.,B=max(1,H//2),eps=.08,a=1.)
  for mode in ['fixed','scenario','calibrated']:
   ref=max((gc.evaluate(x,d,mode) for x in gc.menu(d)),key=lambda x:x[0])[0] if tier=='large' else gc.solve(d,mode)[0][0];mdl=ConeModel(d,mode);lo,up,c,t,n,dirs,ts=mdl.solve_conic(seconds=6. if tier=='large' else 1.8,nodes=120,seed_lower=ref if tier=='large' else 0.)
   assert up+1e-5>=ref,(tier,seed,mode,lo,ref,up)
   if tier!='large':assert lo<=ref+1e-5,(tier,seed,mode,lo,ref,up)
   rec=dict(tier=tier,seed=seed,H=H,J=H*P,N=sum(d['n']),mode=mode,variables=mdl.nvar,reference=ref,independent_lower=lo,upper=up,combined_lower=max(lo,ref),closed=up-max(lo,ref)<=1e-5,independent_closed=up-lo<=1e-5,calls=c,timed=t,probability_nodes=n,directions=dirs,seconds=ts);rows.append(rec);print(rec,flush=True)
   with Path(__file__).with_name('conic_'+'_'.join(tiers)+'.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':
 import sys
 main(tuple(sys.argv[1:]) or ('small','medium','large'))
