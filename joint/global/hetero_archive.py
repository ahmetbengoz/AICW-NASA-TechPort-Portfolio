"""Raw-data heterogeneous replanning, 20 predeclared draws per edition/start.
Expanded candidate search and two feasible sample paths; NOT exact on archive scale.
No validation results used in planning. The old homogeneous search certificate
bounds each new objective from above after scaling by max(q).
"""
from engine import *
import ctypes as C
from scipy.optimize import milp,Bounds,LinearConstraint
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
lib=C.CDLL('./hetero.so').hetero
lib.argtypes=[C.c_int]*2+[C.c_void_p]*8+[C.c_double]+[C.c_void_p]*2
lib.restype=None
MODES=['fixed','scenario','calibrated']
def optimize_hetero(d,a,e,b,A,q,pr,f):
 h=d.H;j=len(A);u=np.zeros((j,6));m=np.zeros((j,3,h),np.int32)
 args=[np.ascontiguousarray(v,dtype=t) for v,t in zip([d.n,a,e,b,A,q,pr,f],[np.int32]+[float]*7)]
 lib(h,j,*[v.ctypes.data for v in args],d.eps,u.ctypes.data,m.ctypes.data)
 return u,m
def upper_candidate(d,a,e,b,A,q,pr,f,z):
 # Necessary variance at probability thresholds, weighted Cauchy lower bound.
 # All arithmetic concerns the planning objective, not realised savings.
 Q=q@d.n;g=d.eps-e-(b if z==2 else 0);active=a>0
 F=active@f;den=a@ (1/d.n)
 if z==0: intervals=[(1.,1.)]
 else:intervals=list(zip([0,.25,.5,.75,.9,.99],[.25,.5,.75,.9,.99,1.]))
 best=np.zeros(len(A))
 for lo,hi in intervals:
  w=hi*q+pr
  H=active@w
  if z==0:V=(.5*np.maximum(g,0))**2/log(20)
  elif lo==0:V=np.full(len(A),np.inf)
  else:V=(np.maximum(g,0)/(math.sqrt(log(20))+math.sqrt(-math.log1p(-lo))))**2
  term=np.sqrt(a)@np.sqrt(w)
  with np.errstate(divide='ignore',invalid='ignore'):low=np.divide(term**2,V+den,out=np.zeros_like(term),where=(V+den)>0)
  v=hi*(Q-A)-F-np.maximum(H,low)
  best=np.maximum(best,np.where(g>=0,v,0.))
 return best
def runone_h(args):
 (city,year,fs),draws,smoke=args
 data=[read_block(f,city) for f in fs]
 rows=[]
 for draw in draws:
  for start in ['constructed']+(['recorded'] if city!='zabrze' else []):
   anchor=np.array([i for f in fs for i in selected(f)]) if start=='recorded' else None
   d,(archive,y)=split(data,draw,city,year,anchor);d.eps=.01;d.ct=d.cf=100;d.price=1;d.delta=.1;d.B=math.ceil(.2*d.k)
   d.beta=np.minimum(1,np.sqrt(log(2*d.J/d.delta)/(2*(d.T-d.n))))
   t0=time.perf_counter();X,count=candidates(d);a,e,b,t,r=coeff(d,X);A=d.ct*t+d.cf*r
   sel=(t<=d.B)&(e<=d.eps);X=X[sel];a=a[sel];e=e[sel];b=b[sel];A=A[sel];menu=np.flatnonzero(sel)<count
   Astar,Y,Qbest,_=completion(d,y);F=d.N+Astar
   order=np.argsort(np.argsort(d.n,kind='stable'),kind='stable')%3
   configs=[('mixed_access_q0.25',.25,[1.,48/31,61/31]),('mixed_total_q0.5',.5,[1.,73/56,86/56])]
   if smoke:configs+=[('homogeneous',1.,[1.,1.,1.])]
   for tag,q0,price in configs:
    q=np.ones(d.H) if tag=='homogeneous' else q0*np.array([.5,.75,1.])[order]
    pr=np.array(price)[order]-1;f=np.zeros(d.H) if tag=='homogeneous' else np.array([0.,5.,10.])[order]
    u,m=optimize_hetero(d,a,e,b,A,q,pr,f)
    if tag=='homogeneous':
     ref,_=optimize(d.n,a,e,b,A,1.,d.eps);assert np.allclose(ref[:,:3],u[:,:3],atol=1e-6)
    for j,mode in enumerate(MODES):
     uc=upper_candidate(d,a,e,b,A,q,pr,f,j);assert (u[:,j]<=uc+1e-5).all()
     root=min(float(q@d.n),float(q.max()*bound(d,j==2)))
     for pol,mask in [('expanded',np.ones(len(X),bool)),('menu',menu)]:
      ix=np.flatnonzero(mask);i=ix[np.argmax(u[ix,j])] if len(ix) else None
      S=0.;early=False;false=False;M=0;P=0.;cost=F;loss=None if Y is None else (d.R-Y)@y/d.k;regret=None if Y is None else Qbest-Y@y/d.k
      if i is not None and u[i,j]>1e-8:
       S=float(u[i,j]);v=m[i,j];M=int(v.sum());P=float(pr@v+f@(v>0));U=verify(d,X[i],v,a[i],archive)[0];early=U<=d.eps+1e-12
       true=(d.R-X[i])@y/d.k;false=bool(early and true>d.eps+1e-12)
       if early:cost=F-(q@(d.n-v)-A[i]+Astar-P);loss=true;regret=Qbest-X[i]@y/d.k
       else:cost=F+P
      ub=float(max(0.,uc[ix].max(initial=0.)))
      assert S<=root+1e-5 and S<=ub+1e-5
      rows.append(dict(city=city,year=year,draw=draw,start=start,scenario=tag,mode=mode,policy=pol,score=S,candidate_upper=ub,global_upper=root,attempt=S>0,early=early,error=false,reads=M,premium=P,completion=F,cost=cost,saving=100*(1-cost/F),loss=loss,regret=regret,elapsed=time.perf_counter()-t0))
 return rows
if __name__=='__main__':
 mode=sys.argv[1];assert mode in ['smoke','full'];smoke=mode=='smoke'
 specs=inventory(sys.argv[2:]);tasks=[(s,range(0,1) if smoke else range(i,i+5),smoke) for s in (specs[-1:] if smoke else specs) for i in ([0] if smoke else range(0,20,5))]
 with ProcessPoolExecutor(5) as pool: rows=sum(pool.map(runone_h,tasks),[])
 a=pd.DataFrame(rows);a.to_csv('hetero_'+mode+'.csv',index=False)
 if not smoke:
  assert len(a)==280*2*3*2
  s=a.groupby(['start','scenario','mode','policy']).agg(n=('score','size'),mean=('saving','mean'),worst=('saving','min'),attempt=('attempt','sum'),early=('early','sum'),error=('error','sum'),score=('score','mean'),candidate_upper=('candidate_upper','mean'),global_upper=('global_upper','mean'))
  s.to_csv('hetero_archive_summary.csv');print(s.to_string())
 else:print(a[['scenario','mode','policy','score','candidate_upper','global_upper','saving']].to_string(index=False))
