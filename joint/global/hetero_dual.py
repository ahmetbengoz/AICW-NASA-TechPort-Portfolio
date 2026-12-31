"""Full-space heterogeneous certificate using separable Lagrangian relaxation.
No candidate pool enters the lower bound. c_h=1 in the archive experiment.
"""
import math
import numpy as np
from scipy.optimize import linprog
from types import SimpleNamespace
L=math.log(20)
class District:
 def __init__(self,d,h,q,pr,f):
  I=np.flatnonzero(d.g==h);R=d.R[I].astype(bool);self.I=I
  self.rr=I[R];self.oo=I[~R];self.n=int(d.n[h]);self.q=q;self.pr=pr;self.f=f
  r,o=np.meshgrid(np.arange(len(self.rr)+1),np.arange(len(self.oo)+1),indexing='ij')
  x=r+o;t=np.maximum(x-d.q[h],0);ok=(x<=d.k)&(t<=d.B)
  self.r=r[ok];self.o=o[ok];self.x=x[ok];self.t=t[ok]
  W=np.minimum(d.L,len(self.rr)-self.r)+np.minimum(d.L,self.o)
  self.a=(W*self.n/(d.k*d.T[h]))**2*(.5+1/self.n)
  self.active=W>0
 def minimum(self,d,v,hi,Q,G,kappa,mult):
  lam,gam,eta=mult;alpha=lam/G;mu=alpha*kappa
  # Exact local minimisation over selected reference and non-reference counts.
  def prefix(I):
   w=alpha*v[I]/d.k-hi*d.cf/Q*(1-d.X[I])
   order=np.argsort(-w,kind='stable');I=I[order]
   return np.r_[0.,np.cumsum(w[order])],np.r_[0.,np.cumsum(v[I])],np.r_[0,np.cumsum(1-d.X[I])]
  ar,er,fr=prefix(self.rr);ao,eo,fo=prefix(self.oo)
  E=(v[self.rr].sum()-er[self.r]-eo[self.o])/d.k
  A=d.ct*self.t+d.cf*(fr[self.r]+fo[self.o])
  w=(hi*self.q+self.pr)/Q
  if w>0:
   m=np.sqrt(mu*self.a/w).clip(1,self.n);m1=np.floor(m);m2=np.ceil(m)
   def z(m):return w*m+mu*self.a*(1/m-1/self.n)
   m=np.where(z(m1)<=z(m2),m1,m2)
  else:m=np.full(len(A),self.n if mu>0 else 1.)
  m=np.where(self.active,m,0.)
  V=self.a*(1/m.clip(1)-1/self.n)
  B=max(1,d.B);C=(hi*A+(hi*self.q+self.pr)*m+self.f*self.active)/Q
  gradients=np.stack([(E+kappa*V)/G,self.x/d.k,self.t/B])
  vals=C+np.asarray(mult)@gradients
  i=np.argmin(vals)
  return float(vals[i]),gradients[:,i],float(C[i])
def interval_bound(d,ds,v,Q,G,lo,hi,inc,mode,iterations):
 # Positive p implies g >= sqrt(L V); for p >= lo, a stronger necessary inequality.
 C=2*math.sqrt(L) if mode==0 else math.sqrt(L)+math.sqrt(-math.log1p(-lo))
 # For 0 <= g <= G, g^2 <= G*g. Therefore E + C^2 V/G <= eps.
 kap=C*C/G
 rhs=np.array([d.eps/G,1.,d.B/max(1,d.B)])
 cuts=[];intercepts=[];best=-math.inf
 def evaluate(x):
  nonlocal best
  gg=-rhs.copy();base=0.
  for s in ds:
   _,g,c=s.minimum(d,v,hi,Q,G,kap,x);gg+=g;base+=c
  val=base+gg@x;best=max(best,val)
  cuts.append(np.r_[-gg,1.]);intercepts.append(base)
 for x in ([0.,0.,0.],[.1,-.1,0.],[1.,0.,0.]):evaluate(np.array(x))
 for _ in range(iterations):
  if hi*Q-best*Q<=inc+1e-6:break
  sol=linprog([0.,0.,0.,-1.],A_ub=np.array(cuts),b_ub=np.array(intercepts),bounds=[(0,8),(-30,30),(0,20),(None,None)],method='highs',options={'threads':1})
  if not sol.success:break
  x=sol.x[:3]
  if sol.x[3]<=best+1e-8:break
  evaluate(x)
 # Only evaluated dual points are used; finite master iteration is safe.
 return max(0.,hi*Q-Q*best+max(1e-5,1e-7*Q))
def global_dual(d,q,pr,f,mode,inc=0.,iterations=10):
 Q=float(q@d.n)
 if Q<=0:return 0.
 v=d.z+(mode==2)*(2*d.R-1)*d.beta[d.g]
 # Unrestricted top-k supplies a safe forecast slack upper bound.
 G=float(d.eps+(np.sort(v)[-d.k:].sum()-d.R@v)/d.k)
 if G < -1e-10:return 0.
 G=max(1e-8,G+1e-10)
 ds=[District(d,h,q[h],pr[h],f[h]) for h in range(d.H)]
 intervals=[(1.,1.)] if mode==0 else [(0.,.5),(.5,.85),(.85,.97),(.97,1.)]
 upper=0.
 for lo,hi in intervals:
  if hi*Q<=inc:upper=max(upper,hi*Q);continue
  u=interval_bound(d,ds,v,Q,G,lo,hi,inc,mode,iterations)
  upper=max(upper,u)
 return min(Q,upper)
