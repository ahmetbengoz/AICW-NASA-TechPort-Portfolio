"""Adaptive full-space bound, splitting slack and success-probability intervals.
All evaluated dual multipliers are feasible; unresolved boxes retain their bounds.
"""
import math,heapq,warnings
import numpy as np
from scipy.optimize import linprog
from hetero_dual import District,L
warnings.filterwarnings('ignore',message='Unrecognized options detected')
def cap_slack(d,v):
 # Compare every list to the district-top list with original quotas.
 # Any quota change admits at most B entering and B departing top-prefix items.
 top=[];rest=[]
 for h in range(d.H):
  z=np.sort(v[d.g==h])[::-1];top.extend(z[:d.q[h]]);rest.extend(z[d.q[h]:])
 a=np.sort(top);b=np.sort(rest)[::-1];n=min(len(a),len(b),d.B)
 qmax=float(sum(top)+np.maximum(b[:n]-a[:n],0).sum())
 return d.eps+(qmax-d.R@v)/d.k
class BoxDistrict(District):
 def minimum_box(self,d,v,hi,Q,G,kappa,mult):
  lam,gam,eta,sl,sh=mult;alpha=(lam+sl-sh)/G;mu=lam*kappa/G
  def prefix(I):
   w=alpha*v[I]/d.k-hi*d.cf/Q*(1-d.X[I]);o=np.argsort(-w,kind='stable');I=I[o]
   return np.r_[0.,np.cumsum(v[I])],np.r_[0,np.cumsum(1-d.X[I])]
  er,fr=prefix(self.rr);eo,fo=prefix(self.oo)
  E=(v[self.rr].sum()-er[self.r]-eo[self.o])/d.k
  A=d.ct*self.t+d.cf*(fr[self.r]+fo[self.o])
  w=(hi*self.q+self.pr)/Q
  if w>0:
   m=np.sqrt(mu*self.a/w).clip(1,self.n);m1=np.floor(m);m2=np.ceil(m)
   def z(m):return w*m+mu*self.a*(1/m-1/self.n)
   m=np.where(z(m1)<=z(m2),m1,m2)
  else:m=np.full(len(A),self.n if mu>0 else 1.)
  m=np.where(self.active,m,0.);V=self.a*(1/m.clip(1)-1/self.n)
  C=(hi*A+(hi*self.q+self.pr)*m+self.f*self.active)/Q
  grad=np.stack([(E+kappa*V)/G,self.x/d.k,self.t/max(1,d.B),E/G,-E/G])
  vals=C+np.asarray(mult)@grad;i=np.argmin(vals)
  return grad[:,i],float(C[i])
def box_bound(d,ds,v,Q,G,a,b,l,u,mode,inc,parent,iterations=12):
 if u*Q<=inc+1e-8:return min(parent,u*Q)
 C=2*math.sqrt(L) if mode==0 else math.sqrt(L)+math.sqrt(-math.log1p(-l))
 # a,b are fractions of G. Secant dominates g^2 on [aG,bG].
 kappa=C*C/((a+b)*G)
 rhs=np.array([d.eps/G-a*b/(a+b),1.,d.B/max(1,d.B),d.eps/G-a,-d.eps/G+b])
 cuts=[];intercepts=[];best=-math.inf
 def evaluate(x):
  nonlocal best
  grad=-rhs.copy();cost=0.
  for s in ds:
   gg,cc=s.minimum_box(d,v,u,Q,G,kappa,x);grad+=gg;cost+=cc
  val=cost+grad@x;best=max(best,val);cuts.append(np.r_[-grad,1.]);intercepts.append(cost)
 for x in ([0.,0.,0.,0.,0.],[.1,-.1,0.,0.,0.],[1.,0.,0.,0.,0.]):evaluate(np.array(x))
 for _ in range(iterations):
  if u*Q-best*Q<=inc+1e-6:break
  res=linprog([0.,0.,0.,0.,0.,-1.],A_ub=np.array(cuts),b_ub=np.array(intercepts),bounds=[(0,12),(-30,30),(0,20),(0,12),(0,12),(None,None)],method='highs',options={'threads':1})
  if not res.success or res.x[-1]<=best+1e-8:break
  evaluate(res.x[:5])
 return min(parent,max(0.,u*Q-best*Q+max(1e-5,1e-7*Q)))
def refine(d,q,pr,f,mode,inc,prior,budget=24):
 Q=float(q@d.n)
 if Q<=0 or prior<=inc+1e-8:return max(0.,prior),0
 v=d.z+(mode==2)*(2*d.R-1)*d.beta[d.g];G=cap_slack(d,v)
 if G < -1e-10:return 0.,0
 G=max(1e-8,G+1e-10);ds=[BoxDistrict(d,h,q[h],pr[h],f[h]) for h in range(d.H)]
 probs=[(1.,1.)] if mode==0 else [(0.,.5),(.5,.85),(.85,.97),(.97,1.)]
 heap=[];calls=0
 def push(a,b,l,u,parent,depth):
  nonlocal calls
  U=box_bound(d,ds,v,Q,G,a,b,l,u,mode,inc,parent)
  calls+=1;heapq.heappush(heap,(-U,calls,a,b,l,u,depth))
 for l,u in probs:
  for a,b in [(0.,.5),(.5,1.)]:push(a,b,l,u,prior,0)
 while heap and calls+2<=budget:
  neg,_,a,b,l,u,depth=heapq.heappop(heap);U=-neg
  if U<=inc+1e-6:
   heapq.heappush(heap,(neg,-1,a,b,l,u,depth));break
  if depth%2==0 or mode==0:
   m=(a+b)/2;push(a,m,l,u,U,depth+1);push(m,b,l,u,U,depth+1)
  else:
   m=(l+u)/2;push(a,b,l,m,U,depth+1);push(a,b,m,u,U,depth+1)
 return max(inc,-heap[0][0] if heap else 0.),calls
