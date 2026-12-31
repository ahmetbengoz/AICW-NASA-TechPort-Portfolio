"""Preregistered-by-code common-pool factorial and strong economic benchmarks.
The pool is not the full feasible set; the separate dual certificate is full-space.
"""
from hetero_archive import *
from hetero_dual import global_dual
import warnings
warnings.filterwarnings('ignore',message='Unrecognized options detected')
def pure_transfer(d,v):
 x=d.X.copy();delta=np.zeros(d.H,int);used=np.zeros(d.J,bool)
 yield x.copy()
 for _ in range(d.B):
  add=np.flatnonzero((d.X==0)&(~used)&(delta[d.g]>=0))
  rem=np.flatnonzero((d.X==1)&(~used)&(delta[d.g]<=0))
  if not len(add) or not len(rem):break
  aa=add[np.argsort(-v[add],kind='stable')];rr=rem[np.argsort(v[rem],kind='stable')]
  # Best admissible cross-group pair; enforce no reverse moves within a group.
  choices=[]
  for i in aa[:1]:
   r=rr[d.g[rr]!=d.g[i]]
   if len(r):choices.append((v[i]-v[r[0]],i,r[0]))
  for j in rr[:1]:
   a=aa[d.g[aa]!=d.g[j]]
   if len(a):choices.append((v[a[0]]-v[j],a[0],j))
  if not choices:break
  gain,i,j=max(choices)
  if gain<=0:break
  x[i]=1;x[j]=0;used[[i,j]]=True;delta[d.g[i]]+=1;delta[d.g[j]]-=1
  assert np.maximum(delta,0).sum()==(x@(1-d.X))
  yield x.copy()
def scores(d,e,b,V,D,P):
 r=np.sqrt(np.maximum(0,V)*math.log(20));s=[]
 for j in range(3):
  g=d.eps-e-(b if j==2 else 0)
  if j==0:p=(g>=0)&(r<=.5*g+1e-12)
  else:
   with np.errstate(divide='ignore',invalid='ignore',over='ignore'):
    p=np.where(V<=1e-16,(g>=0).astype(float),-np.expm1(-np.maximum(0,g-r)**2/V))
  s.append(np.where(D>0,np.maximum(0,p*D-P),0))
 return np.array(s).T
def proportional(d,a,e,b,A,q,pr,f):
 active=a>0;u=np.zeros((len(A),3));m=np.zeros((len(A),3,d.H),np.int32);Q=q@d.n
 # Fixed grid specified before the run, includes minimum active sample and census.
 for frac in np.unique(np.r_[0.,np.geomspace(1e-5,1.,48),np.linspace(0,1,81)]):
  v=active*np.ceil(frac*d.n).clip(1);V=(a*(1/v.clip(1)-1/d.n)).sum(1);P=v@pr+active@f;D=Q-v@q-A
  s=scores(d,e,b,V,D,P)
  for z in range(3):
   sel=s[:,z]>u[:,z]+1e-10;u[sel,z]=s[sel,z];m[sel,z]=v[sel].astype(np.int32)
 return u,m
def one(args):
 (city,year,fs),draws,smoke=args
 data=[read_block(f,city) for f in fs];rows=[];bounds=[]
 for draw in draws:
  for start in ['constructed']+(['recorded'] if city!='zabrze' else []):
   anchor=np.array([i for f in fs for i in selected(f)]) if start=='recorded' else None
   d,(archive,y)=split(data,draw,city,year,anchor);d.eps=.01;d.ct=d.cf=100;d.price=1;d.delta=.1;d.B=math.ceil(.2*d.k)
   d.beta=np.minimum(1,np.sqrt(log(2*d.J/d.delta)/(2*(d.T-d.n))))
   X,count=candidates(d);original=len(X);pool={x.tobytes():x for x in X}
   for v in [d.f,d.z,d.z+(2*d.R-1)*d.beta[d.g],d.z+.02*d.R]:
    for x in pure_transfer(d,v):pool.setdefault(x.tobytes(),x)
   X=np.array(list(pool.values()));a,e,b,t,r=coeff(d,X);A=d.ct*t+d.cf*r
   sel=(t<=d.B)&(e<=d.eps+1e-12);menu=np.flatnonzero(sel)<count;old=np.flatnonzero(sel)<original
   X,a,e,b,t,r,A=[v[sel] for v in [X,a,e,b,t,r,A]];s=r-t;assert (s>=0).all()
   Astar,Y,Qbest,_=completion(d,y);F=d.N+Astar
   order=np.argsort(np.argsort(d.n,kind='stable'),kind='stable')%3
   configs=[('mixed_access_q0.25',.25,[1.,48/31,61/31]),('mixed_total_q0.5',.5,[1.,73/56,86/56])]
   for tag,q0,price in configs:
    q=q0*np.array([.5,.75,1.])[order];pr=np.array(price)[order]-1;f=np.array([0.,5.,10.])[order]
    ug,mg=optimize_hetero(d,a,e,b,A,q,pr,f);up,mp=proportional(d,a,e,b,A,q,pr,f)
    u=np.maximum(ug[:,:3],up);m=np.where((up>ug[:,:3])[:,:,None],mp,mg)
    for z,mode in enumerate(MODES):
     uc=upper_candidate(d,a,e,b,A,q,pr,f,z)
     assert (u[:,z]<=uc+1e-5).all()
     root=min(float(q@d.n),float(q.max()*bound(d,z==2)))
     t0=time.perf_counter();inc=float(u[:,z].max(initial=0))
     dual=global_dual(d,q,pr,f,z,inc,iterations=8) if root>inc+1e-7 else root
     assert dual>=inc-1e-4,(city,year,draw,start,tag,mode,dual,inc)
     new=min(root,max(inc,dual));bounds.append(dict(city=city,year=year,draw=draw,start=start,scenario=tag,mode=mode,score=inc,root=root,dual=dual,global_upper=new,pool_upper=float(uc.max(initial=0)),seconds=time.perf_counter()-t0))
     eligible=(e+(b if z==2 else 0)<=d.eps+1e-12)
     def pick(mask,values):
      ix=np.flatnonzero(mask);return int(ix[np.argmax(values[ix])]) if len(ix) else None
     policies={}
     for T in (0,1):
      for S in (0,1):
       for O in (0,1):
        mask=((t==0)|bool(T))&((s==0)|bool(S))
        vv,mm=(u,m) if O else (up,mp)
        policies[f'a{T}{S}{O}']=(pick(mask,vv[:,z]),vv,mm)
     policies['completion']=(None,u,m)
     policies['menu']=(pick(menu,u[:,z]),u,m)
     policies['old_expanded']=(pick(old,ug[:,z]),ug,mg)
     policies['margin']=(pick(eligible,-(e+(b if z==2 else 0))),u,m)
     policies['shortcut']=(pick(eligible,uc),u,m)
     policies['fee']=(pick(eligible,-A),u,m)
     cache={}
     for pol,(i,vv,mm) in policies.items():
      S=0.;early=error=False;M=0;P=0.;cost=F;loss=None if Y is None else (d.R-Y)@y/d.k;regret=None if Y is None else Qbest-Y@y/d.k
      tt=rr=ss=0;act=0.;alloc=np.zeros(d.H,int);xid='';ploss=None;U=None
      if i is not None and vv[i,z]>1e-8:
       S=float(vv[i,z]);alloc=mm[i,z];M=int(alloc.sum());P=float(pr@alloc+f@(alloc>0));key=(i,tuple(alloc))
       if key not in cache:cache[key]=verify(d,X[i],alloc,a[i],archive)[0]
       U=cache[key];early=U<=d.eps+1e-12
       ploss=float((d.R-X[i])@y/d.k);error=bool(early and ploss>d.eps+1e-12)
       tt,rr,ss=int(t[i]),int(r[i]),int(s[i]);act=float(A[i]);xid=hashlib.sha256(X[i].tobytes()).hexdigest()
       if early:cost=F-(q@(d.n-alloc)-A[i]+Astar-P);loss=ploss;regret=Qbest-X[i]@y/d.k
       else:cost=F+P
      rows.append(dict(city=city,year=year,draw=draw,start=start,scenario=tag,mode=mode,policy=pol,score=S,attempt=S>0,early=early,error=error,reads=M,premium=P,completion=F,cost=cost,saving=100*(1-cost/F),allin_saving=100*(F-cost)/(F+d.T.sum()-d.N),loss=loss,regret=regret,t=tt,r=rr,s=ss,action=act,m=':'.join(map(str,alloc)),portfolio_sha=xid,attemptloss=ploss,verification_upper=U))
     assert policies['a111'][0] is None or abs(inc-u[policies['a111'][0],z])<1e-8
 return rows,bounds
if __name__=='__main__':
 smoke=sys.argv[1]=='smoke';specs=inventory(sys.argv[2:]);tasks=[(s,range(1) if smoke else range(i,i+5),smoke) for s in (specs[-1:] if smoke else specs) for i in ([0] if smoke else range(0,20,5))]
 with ProcessPoolExecutor(5) as pool:
  allrows=[];allbounds=[]
  for rows,bounds in pool.map(one,tasks):
   allrows+=rows;allbounds+=bounds;print(len(allrows),len(allbounds),flush=True)
 a=pd.DataFrame(allrows);b=pd.DataFrame(allbounds);suffix='smoke' if smoke else 'full'
 assert not a.duplicated(['city','year','draw','start','scenario','mode','policy']).any()
 if not smoke:assert len(b)==1680 and len(a)==1680*14
 a.to_csv('final_'+suffix+'.csv',index=False);b.to_csv('final_bounds_'+suffix+'.csv',index=False)
 print(a.groupby(['start','scenario','mode','policy']).saving.mean().to_string())
