"""Direct binary project / local sample state MILP bounds for all 3 planning objectives.
Uses no four-class portfolio reduction and no greedy sample prefix. Numerical bounds
are subject to HiGHS tolerances; time-limited intervals remain open.
"""
import math,time,heapq,csv
from pathlib import Path
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import coo_matrix,csr_matrix,vstack
import global_check as gc
LOG=math.log(20); TOL=1e-7
class Model:
 def __init__(self,d,mode):
  self.d=d;self.mode=mode;self.N=sum(d['n']);k=len(d['R']);R=d['R'];X0=d['X0'];I0=sum([list(I) for I in d['groups']],[]);J=len(I0);H=len(d['groups']);idx={i:j for j,i in enumerate(I0)}
  A=[d['cf']*(i not in X0) for i in I0]+[d['ct']]*H;M=[0.]*(J+H);V=M.copy();ub=[1.]*J+[float(d['B'])]*H
  w=np.array([d['score'][i]+((2*(i in R)-1)*d['beta'][h] if mode=='calibrated' else 0) for h,I in enumerate(d['groups']) for i in I]);self.offset=d['eps']-sum(w[idx[i]] for i in R)/k;g=list(w/k)+[0.]*H;self.gmax=max(0.,self.offset+sum(sorted(w,reverse=True)[:k])/k)
  rr=[];cc=[];vv=[];lb=[];hi=[]
  def row(dic,l,u):
   ix=len(lb);lb.append(l);hi.append(u)
   for j,v in dic.items():
    if v:rr.append(ix);cc.append(j);vv.append(v)
  row({j:1 for j in range(J)},k,k);row({J+h:1 for h in range(H)},0,d['B'])
  for h,I in enumerate(d['groups']):
   r=[idx[i] for i in I if i in R];o=[idx[i] for i in I if i not in R];n=d['n'][h];T=d['T'][h];L=d['L'][h]
   row({**{idx[i]:1 for i in I},J+h:-1},-np.inf,len(set(I)&X0));z=[];ul={j:1 for j in r};uu={j:1 for j in r};vl={j:1 for j in o};vu={j:1 for j in o}
   for u in range(min(L,len(r))+1):
    for v in range(min(L,len(o))+1):
     W=min(L,u)+min(L,v);c=(W*n/(k*T))**2*(.5+1/n)
     for m in (range(1,n+1) if W else [0]):
      j=len(A);z.append(j);ul[j]=u;uu[j]=(len(r) if u==L else u);vl[j]=-v;vu[j]=-(len(o) if v==L else v);A.append(0.);M.append(m);V.append(c*(1/m-1/n) if m else 0.);g.append(0.);ub.append(1.)
   row({j:1 for j in z},1,1);row(ul,-np.inf,len(r));row(uu,len(r),np.inf);row(vl,0,np.inf);row(vu,-np.inf,0)
  self.A=np.array(A);self.M=np.array(M);self.V=np.array(V);self.g=np.array(g);self.nvar=len(ub);self.bounds=Bounds(0,np.array(ub));self.int=np.ones(self.nvar);self.C=coo_matrix((vv,(rr,cc)),shape=(len(lb),self.nvar)).tocsr();self.lb=np.array(lb);self.hi=np.array(hi)
 def node(self,lo,hi,p0,p1,seconds):
  a=self.d['a'];kap=.25/LOG if self.mode=='fixed' else 1/(math.sqrt(LOG)+math.sqrt(-math.log1p(-p0)))**2;c=p1*self.A+(p1+a-1)*self.M
  mat=vstack([self.C,csr_matrix(self.g.reshape(1,-1)),csr_matrix((1e4*(self.V-kap*(lo+hi)*self.g)).reshape(1,-1)),csr_matrix((self.A+a*self.M).reshape(1,-1))],format='csc')
  res=milp(c,integrality=self.int,bounds=self.bounds,constraints=LinearConstraint(mat,np.r_[self.lb,lo-self.offset,-np.inf,-np.inf],np.r_[self.hi,hi-self.offset,1e4*kap*((lo+hi)*self.offset-lo*hi),self.N]),options={'time_limit':max(.03,seconds),'mip_rel_gap':0.0})
  if res.status==2:return 0.,0.,res.status,None
  dual=getattr(res,'mip_dual_bound',None);upper=p1*self.N-(dual if dual is not None and np.isfinite(dual) else 0.);val=0.;detail=None
  if res.x is not None:
   x=np.rint(res.x);cv=self.C@x
   if np.all(cv>=self.lb-1e-8) and np.all(cv<=self.hi+1e-8) and np.all(x<=self.bounds.ub+1e-8) and np.all(x>=0):
    g=self.offset+float(self.g@x);V=max(0.,float(self.V@x));A=float(self.A@x);M=float(self.M@x);r=math.sqrt(LOG*V)
    p=float(g>=-1e-10 and r<=.5*max(g,0)+1e-10) if self.mode=='fixed' else (float(g>=-1e-10) if V<=1e-15 else (-math.expm1(-(g-r)**2/V) if g>r else 0.))
    val=max(0.,p*(self.N-A-M)-(a-1)*M);detail=(g,V,p,A,M)
  return val,max(0.,upper),res.status,detail
 def solve(self,seconds=1.0,nodes=12,seed_lower=0.):
  st=time.perf_counter();inc=seed_lower;ind=0.;Q=[(-self.N,0,0.,self.gmax,1. if self.mode=='fixed' else 0.,1.)];serial=1;calls=0;timed=0
  while Q and calls<nodes and time.perf_counter()-st<seconds:
   neg,_,lo,hi,p0,p1=heapq.heappop(Q);prior=-neg
   if prior<=inc+TOL:continue
   p0=max(p0,inc/self.N) if self.mode!='fixed' else p0
   if p0>=p1-1e-14 and self.mode!='fixed':continue
   val,up,status,detail=self.node(lo,hi,p0,p1,min(3.,seconds-(time.perf_counter()-st)));calls+=1;timed+=int(status==1);up=min(prior,up);inc=max(inc,val);ind=max(ind,val)
   if up<=inc+TOL:continue
   if status not in [0,2]:heapq.heappush(Q,(-up,serial,lo,hi,p0,p1));serial+=1;break
   if self.mode!='fixed' and p1-p0>1e-8 and ((detail is not None and detail[2]>=p0-1e-10) or hi-lo<=1e-10):
    mid=(p0+p1)/2;ch=[(lo,hi,p0,mid),(lo,hi,mid,p1)]
   elif hi-lo>1e-10:
    mid=(lo+hi)/2;ch=[(lo,mid,p0,p1),(mid,hi,p0,p1)]
   elif self.mode!='fixed' and p1-p0>1e-8:
    mid=(p0+p1)/2;ch=[(lo,hi,p0,mid),(lo,hi,mid,p1)]
   else:heapq.heappush(Q,(-up,serial,lo,hi,p0,p1));serial+=1;break
   for l,h,u,v in ch:heapq.heappush(Q,(-up,serial,l,h,u,v));serial+=1
  return ind,max(inc,-Q[0][0] if Q else 0.),calls,timed,time.perf_counter()-st

def main():
 rows=[];specs=[('small',71000+i,2,5,(7,12),10) for i in range(4)]+[('medium',72000+i,3,7,(15,30),24) for i in range(3)]+[('large',73000,6,12,(30,60),60),('large',74000,10,12,(35,60),60)]
 for tier,seed,H,P,nrange,pilot in specs:
  d=gc.instance(seed,H=H,P=P,nrange=nrange,pilot=pilot)
  if tier=='large':d.update(ct=2.,cf=1.,B=max(1,H//2),eps=.08,a=1.)
  for mode in ['fixed','scenario','calibrated']:
   st=time.perf_counter();ref=max((gc.evaluate(x,d,mode) for x in gc.menu(d)),key=lambda x:x[0])[0] if tier=='large' else gc.solve(d,mode)[0][0];rs=time.perf_counter()-st
   model=Model(d,mode);lo,up,calls,timed,ts=model.solve(seconds=2.5 if tier=='large' else 1.5,nodes=30)
   assert up+1e-5>=ref,(tier,seed,mode,lo,ref,up)
   if tier!='large':assert lo<=ref+1e-5,(tier,seed,mode,lo,ref,up)
   r=dict(tier=tier,seed=seed,H=H,J=H*P,N=sum(d['n']),mode=mode,variables=model.nvar,reference_type='menu lower bound' if tier=='large' else 'exact structural solver',reference=ref,reference_seconds=rs,milp_lower=lo,milp_upper=up,combined_lower=max(lo,ref),closed=up-max(lo,ref)<=1e-5,milp_calls=calls,timed_nodes=timed,milp_seconds=ts);rows.append(r);print(r,flush=True)
   with Path(__file__).with_name('independent_milp_retry_results.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
