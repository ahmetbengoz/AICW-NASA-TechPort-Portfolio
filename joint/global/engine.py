import ctypes as C, os, time, resource, sys, math, hashlib, json, csv
from pathlib import Path
from legacy.run import *
from legacy.extend import selected
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import hstack,eye
from scipy.stats import norm
from types import SimpleNamespace as NS
from threadpoolctl import threadpool_limits
threadpool_limits(1)
log=np.log
sweep=C.CDLL('./sweep.so').sweep
sweep.argtypes=[C.c_int]*2+[C.c_void_p]*5+[C.c_double]*2+[C.c_void_p]*2
sweep.restype=None
def optimize(n,a,e,b,A,p,eps):
 h=len(n);j=len(A)
 u=np.zeros((j,6));m=np.zeros((j,3,h),np.int32)
 args=[np.ascontiguousarray(v,dtype=t) for v,t in zip([n,a,e,b,A],[np.int32]+[float]*4)]
 sweep(h,j,*[v.ctypes.data for v in args],p,eps,u.ctypes.data,m.ctypes.data)
 return u,m
def inventory(paths):
 specs=[];dig=hashlib.sha256();files={}
 for city,ys in CITIES.items():
  for year in ys:
   fs=sorted(Path(paths[0 if city=='warszawa' else -1]).glob(f'poland_{city}_{year}_?*.pb'))
   for f in fs:
    sha=hashlib.sha256(f.read_bytes());files[f.name]=sha.hexdigest();dig.update(f.name.encode()+b'\0'+sha.digest())
   specs.append((city,year,fs))
 assert dig.hexdigest()==EXPECTED and len(files)==180
 Path('inputs.json').write_text(json.dumps(files,indent=1))
 return specs
def order(v,d):return np.lexsort((d.ids,-v))
def rank(v,d):
 o=order(v,d);X=np.zeros(len(v),int)
 for h,b in enumerate(d.q):X[o[d.g[o]==h][:b]]=1
 plus=o[X[o]==0];minus=o[X[o]==1][::-1]
 pos=np.argsort(o)
 yield X.copy()
 for i,j in zip(plus,minus):
  if pos[i]>pos[j]:break
  X[i]=1;X[j]=0
  yield X.copy()
def best(v,d):
 from itertools import islice
 return list(islice(rank(v,d),d.B+1))[-1]
def split(data,draw,city,year,anchor):
 T=np.array([a.shape[0] for _,a in data]);sizes=np.array([len(i) for i,_ in data])
 g=np.repeat(np.arange(len(T)),sizes);J=len(g);k=math.ceil(J/5);u=T//10;n=T-2*u
 rng=np.random.default_rng([20261231,year,draw])
 a=[x[rng.permutation(t)] for (_,x),t in zip(data,T)]
 def shares(U):return np.concatenate([x[:i].sum(axis=0).A1/i for x,i in zip(a,U)])
 d=NS(T=T,g=g,J=J,n=n,H=len(n),N=n.sum(),L=LIMIT[city],ids=np.concatenate([i for i,_ in data]),f=shares(u),z=shares(2*u),q=hamilton(sizes,k,sizes),G=np.eye(len(n))[g].T)
 d.X=next(rank(d.f,d)) if anchor is None else anchor
 d.q=(d.G@d.X).astype(int);d.k=int(sum(d.q));d.R=np.zeros(J,int);d.R[order(d.f,d)[:d.k]]=1
 return d,(a,shares(T))
def completion(d,y):
 Y=best(y,d);qmax=Y@y/d.k;target=d.R@y-d.k*d.eps
 if Y@y<target-1e-10:return 0,None,qmax,0
 J,H=d.J,d.H
 c=np.r_[d.cf*(1-d.X),np.full(H,d.ct)]
 cons=np.vstack([np.r_[np.ones(J),np.zeros(H)],np.r_[y*1e5,np.zeros(H)],np.c_[d.G,-np.eye(H)],np.r_[np.zeros(J),np.ones(H)]])
 l=np.r_[d.k,target*1e5,np.full(H+1,-np.inf)];r=np.r_[d.k,np.inf,d.q,d.B]
 res=milp(c,integrality=np.ones(J+H),bounds=Bounds(0,np.r_[np.ones(J),np.full(H,d.B)]),constraints=LinearConstraint(cons,l,r),options={'mip_rel_gap':0,'time_limit':15})
 assert res.success,res.message
 X=np.rint(res.x[:J]).astype(int);A=fee(X,d)
 assert X@y>=target-1e-9 and abs(res.fun-A)<1e-5 and X.sum()==d.k,(X@y-target,res.fun,A,X.sum(),d.k)
 return A,X,qmax,res.mip_node_count
def fee(X,d):return d.ct*np.maximum(d.G@X-d.q,0).sum()+d.cf*(X@(1-d.X))
def coeff(d,X):
 D=d.R-X
 W=np.minimum(d.L,np.maximum(D,0)@d.G.T)+np.minimum(d.L,np.maximum(-D,0)@d.G.T)
 a=(W*d.n/(d.k*d.T))**2*(1+2/d.n.clip(1))/2
 e=D@d.z/d.k;b=abs(D)@d.G.T@d.beta/d.k
 t=np.maximum(X@d.G.T-d.q,0).sum(1)
 r=X@(1-d.X)
 return a,e,b,t,r
def candidates(d):
 pool={}
 def add(x):pool[x.tobytes()]=x
 for x in [d.X,d.R]:add(x)
 for v in [d.f,d.z,d.z+.01*d.X,d.z+.04*d.X]:
  for x in rank(v,d):add(x)
 n=len(pool)
 # Additional unrestricted-space incumbents: price/overlap perturbed quota paths.
 for bonus in [.005,.02,.08,.16]:
  for v in [d.z+bonus*d.R,d.z+bonus*(d.R+d.X),d.z+bonus*d.X]:
   for x in rank(v,d):add(x)
 for v in [d.z+(2*d.R-1)*d.beta[d.g],d.R.astype(float)+d.z*.1]:
  for x in rank(v,d):add(x)
 return np.array(list(pool.values())),n
def bound(d,cal):
 # Relax sample constraints. For each transfer stratum, rearrangement bounds
 # pilot quality using at most t transfers, and at most r replacements separately.
 v=d.z+cal*(2*d.R-1)*d.beta[d.g]
 cutoff=d.R@v-d.k*d.eps
 if d.X@v>=cutoff-1e-10:return d.N
 def steps(increments):
  for i,x in enumerate(increments):
   if v@x>=cutoff-1e-10:return i
  return None
 t=steps(islice(rank(v,d),d.B+1))
 if t is None:return 0.
 plus=np.sort(v[d.X==0])[::-1];minus=np.sort(v[d.X==1]);b=min(len(plus),len(minus))
 r=1+np.argmax(np.cumsum(plus[:b]-minus[:b])>=cutoff-d.X@v-1e-10)
 return max(0,d.N-d.ct*t-d.cf*max(t,r))
from itertools import islice
def eb(n,m,sd,W,H):
 if n==m:return 0
 l=math.log(100*H);rho=(1-(m-1)/n if 2*m<=n else (1-m/n)*(1+1/m))
 return min(W*(1-m/n),sd*math.sqrt(2*rho*l/m)+(7/3+3/math.sqrt(2))*W*l/m)
def verify(d,x,m,a,archive):
 delta=np.split(d.R-x,np.cumsum(np.bincount(d.g))[:-1]);hat=(d.R-x)@((d.T-d.n)[d.g]*d.z/d.T[d.g])/d.k
 H=sum((m>0)&(m<d.n));be=0
 for h in np.flatnonzero(m):
  j=m[h];z=delta[h];samples=archive[h][2*(d.T[h]//10):][:j]@z
  W=min(d.L,sum(z==1))+min(d.L,sum(z==-1))
  factor=d.n[h]/(d.k*d.T[h])
  hat+=factor*samples.mean()
  be+=factor*eb(d.n[h],j,samples.std(),W,H)
 V=a@(1/m.clip(1)-1/d.n.clip(1))
 return [hat+math.sqrt(log(20)*V),hat+be,hat+math.sqrt(log(20)*((a*2/(1+2/d.n.clip(1)))@(1/m.clip(1)-1/d.n.clip(1))))]
def solve(d,design):
 X,count=candidates(d)
 a,e,b,t,r=coeff(d,X);A=d.ct*t+d.cf*r;ok=t<=d.B
 menu=(np.arange(len(X))<count)&ok
 sc0=bound(d,False);sc1=bound(d,True)
 I=np.flatnonzero(ok&(e<=d.eps)&(A<d.N))
 u=np.zeros((len(X),6));m=np.zeros((len(X),3,d.H),np.int32)
 
 if len(I):
  u[I],m[I]=optimize(d.n,a[I],e[I],b[I],A[I],d.price,d.eps)
 plans={}
 def put(name,mask,z=0,idx=None,vec=None):
  if idx is None:idx=np.argmax(np.where(mask,u[:,z],-1))
  v=m[idx,z] if vec is None else vec
  score=u[idx,z] if vec is None else d.N-A[idx]-d.price*v.sum()
  upper=(sc1 if z==2 else sc0) if name.startswith('open') else None
  if not mask[idx] or score<=0:
   plans[name]=(None,0.,upper);return
  assert upper is None or upper>=score-1e-5
  plans[name]=((X[idx],v,a[idx],A[idx],e[idx],b[idx],t[idx],r[idx]),score,upper)
 for z,name in enumerate(['fixed','scenario','calibrated']):
  put('menu_'+name,menu,z);put('open_'+name,ok,z)
 put('copy',menu&((X==d.R).all(1)))
 put('local',menu&(t==0));put('transfer',menu&(r==t))
 eligible=menu&(e<=d.eps)
 put('margin',menu&(e==e[menu].min()))
 put('fee',eligible&(A==np.min(A[eligible],initial=np.inf)))
 V=np.maximum(0,d.eps-e)**2*.25/log(20)
 lb=np.maximum((a>0).sum(1),np.sqrt(a).sum(1)**2/np.maximum(V+(a/d.n.clip(1)).sum(1),1e-30))
 ix=np.argmin(np.where(eligible,A+d.price*lb,np.inf))
 put('shortcut',eligible,idx=ix)
 if eligible.any():
  idx=np.flatnonzero(eligible);active=a[idx]>0
  l=np.zeros(len(idx));h=np.ones(len(idx))
  for _ in range(35):
   mid=(l+h)/2;mm=np.ceil(mid[:,None]*d.n).clip(1)*active
   yes=(a[idx]*(1/mm.clip(1)-1/d.n.clip(1))).sum(1)<=V[idx]
   h=np.where(yes,mid,h);l=np.where(yes,l,mid)
  for name,ms in [('proportional',np.ceil(h[:,None]*d.n).clip(1)*active),('active',active*d.n)]:
   i=np.argmin(A[idx]+d.price*ms.sum(1));put(name,eligible,idx=idx[i],vec=ms[i].astype(int))
 else:
  for name in ['proportional','active']:plans[name]=(None,0.,None)
 return plans,X[menu],len(X)
def case(d,hold,key):
 start=time.perf_counter()
 d.beta=np.minimum(1,np.sqrt(log(2*d.J/d.delta)/(2*(d.T-d.n).clip(1))))
 plans,menu,nx=solve(d,key)
 tm=time.perf_counter();archive,y=hold
 Astar,Y,Q,nodes=completion(d,y);F=d.N+Astar
 ym=menu@y;sel=ym>=d.R@y-d.eps*d.k-1e-9
 FM=d.N+min((fee(x,d) for x in menu[sel]),default=0)
 end=time.perf_counter();rows=[];cache={}
 plans['complete']=(None,0.,None)
 for name,(plan,score,upper) in plans.items():
  x=Y;cost=F;ok=False;act=M=t=r=0;v=[0]*d.H;ub=[None]*3;breach=None;tried=None
  if plan:
   xx,v,a,act,e,b,t,r=plan;M=sum(v)
   ck=(xx.tobytes(),tuple(v))
   if ck not in cache:cache[ck]=verify(d,xx,v,a,archive)
   ub=cache[ck];tried=(d.R-xx)@y/d.k
   breach=bool(tried>e+b+1e-12)
   ok=ub[0]<=d.eps+1e-12
   if ok:x=xx;cost=act+d.price*M
   else:cost=F+(d.price-1)*M
  loss=None if x is None else (d.R-x)@y/d.k
  rows.append(dict(**key,hash=EXPECTED,policy=name,k=d.k,J=d.J,N=d.N,pilot=d.T.sum()-d.N,B=d.B,auth=bool(np.maximum(d.G@d.R-d.q,0).sum()<=d.B),F=F,FM=FM,feasible=Y is not None,menu_pass=sel.any(),trials=nx,score=score,upper=upper,gap=None if upper is None else max(0,upper-score),t=t,r=r,s=r-t,M=M,m=':'.join(map(str,v)),attempt=bool(plan),early=ok,identity=bool(ok and M==0),breach=breach,attemptloss=tried,false=bool(ok and tried>d.eps+1e-12),delivered=x is not None,loss=loss,best_quality=Q,completion_loss=None if Y is None else (d.R-Y)@y/d.k,regret=None if x is None else Q-x@y/d.k,action=act if ok else Astar,reads=M if ok else d.N,premium=(d.price-1)*M,cost=cost,total=cost+d.T.sum()-d.N,refined=ub[0],eb=ub[1],basic=ub[2],plan_s=tm-start,complete_s=end-tm,nodes=nodes))
 for row in rows:row.update(verify_s=time.perf_counter()-end,rss=resource.getrusage(0).ru_maxrss)
 return rows
main=(.2,.01,100,100,1,.10)
grid=[(.1,.005,25,100,2,.01),(.3,.02,400,400,4,.05),(1.,.01,100,400,6,.20),(.2,.01,100,100,4,.10),(.2,.01,100,100,2,.10),(.2,.01,100,100,6,.10),(.2,.01,100,100,3,.10),(.2,.01,100,100,10,.10),(.2,.01,100,100,20,.10)]
def runone(args):
 (city,year,files),draws,extra=args
 t0=time.perf_counter();data=[read_block(f,city) for f in files];parse=time.perf_counter()-t0
 rows=[]
 for draw in draws:
  for start in ['constructed']+(['recorded'] if city!='zabrze' else []):
   anchor=np.array([x for f in files for x in selected(f)]) if start=='recorded' else None
   d,hold=split(data,draw,city,year,anchor)
   for i,(cap,d.eps,d.ct,d.cf,d.price,d.delta) in enumerate([main]+(grid if extra and draw==0 else [])):
    d.B=math.ceil(d.k*cap)
    rows.extend(case(d,hold,dict(city=city,year=year,draw=draw,start=start,design=i,cap=cap,eps=d.eps,ct=d.ct,cf=d.cf,price=d.price,delta=d.delta,parse_s=parse)))
 return rows
if __name__=='__main__':
 specs=inventory(sys.argv[2:])
 smoke=sys.argv[1]=='smoke'
 if smoke:specs=specs[-1:]
 tasks=[(s,range(i,i+(1 if smoke else 5)),not smoke) for i in ([0] if smoke else list(range(5,100,5))+[0]) for s in specs]
 with ProcessPoolExecutor(5) as pool:
  with open(sys.argv[1]+'.csv','w') as f:
   for i,rows in enumerate(pool.map(runone,tasks)):
    if not i:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader()
    w.writerows(rows);f.flush();print(i,rows[0]['plan_s'],flush=True)
