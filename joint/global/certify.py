"""Frontier certificate using only planning quantities and the previously achieved objective."""
from engine import *
import heapq
def search(d,z,inc,limit=256):
 start=time.perf_counter();cal=z==2
 w=d.z+cal*(2*d.R-1)*d.beta[d.g]
 threshold=w@d.R-d.k*d.eps
 root=bound(d,cal)
 if root<=inc+1e-7:return inc,inc,0,0,0
 groups=[]
 for h in np.argsort(np.bincount(d.g)):
  for i,j in [(1,1),(0,0),(0,1),(1,0)]:
   ix=np.flatnonzero((d.g==h)&(d.X==i)&(d.R==j))
   if len(ix):groups.append(ix[np.argsort(-w[ix],kind='stable')])
 # Binary include or terminate class; residual best possible quality ignores quota.
 Q=[];cnt=leaves=0;uid=0
 def push(ix,b,chosen):
  nonlocal uid
  if len(chosen)>d.k:return
  need=d.k-len(chosen)
  rest=np.concatenate([groups[ix][b:]]+groups[ix+1:]) if ix<len(groups) else np.array([],int)
  if len(rest)<need:return
  a=np.array(chosen,int);h=np.bincount(d.g[a],minlength=d.H)
  t=np.maximum(h-d.q,0).sum()
  if t>d.B:return
  best=w[a].sum()+(np.partition(w[rest],-need)[-need:].sum() if need else 0)
  if best<threshold-1e-9:return
  r=len(a)-d.X[a].sum()+max(0,need-d.X[rest].sum())
  active=np.unique(d.g[a[d.R[a]==0]]).size
  upper=min(root,d.N-d.ct*t-d.cf*max(t,r)-d.price*active)
  if upper<=inc+1e-7:return
  uid+=1
  heapq.heappush(Q,(-upper,-ix,uid,b,chosen))
 push(0,0,())
 while Q and cnt<limit:
  neg,i,_,b,C=heapq.heappop(Q);i=-i;cnt+=1
  if -neg<=inc+1e-7:break
  if len(C)==d.k:
   x=np.zeros((1,d.J),int);x[0,list(C)]=1
   a,e,bias,t,r=coeff(d,x)
   u,m=optimize(d.n,a,e,bias,d.ct*t+d.cf*r,d.price,d.eps)
   inc=max(inc,u[0,z]);leaves+=1
  else:
   push(i+1,0,C)
   end=b+1==len(groups[i])
   push(i+int(end),0 if end else b+1,C+(groups[i][b],))
 return inc,max(inc,-Q[0][0] if Q else 0),cnt,leaves,len(Q)
def run(args):
 spec,df=args;city,year,fs=spec
 data=[read_block(f,city) for f in fs];rows=[]
 for (draw,st),group in df.groupby(['draw','start']):
  anchor=np.array([v for file in fs for v in selected(file)]) if st=='recorded' else None
  d,_=split(data,draw,city,year,anchor)
  d.eps=.01;d.ct=d.cf=100;d.price=1;d.B=math.ceil(.2*d.k)
  d.beta=np.minimum(1,np.sqrt(log(2*d.J/.1)/(2*(d.T-d.n))))
  for row in group.itertuples():
   z=['open_fixed','open_scenario','open_calibrated'].index(row.policy)
   start=time.perf_counter();v,u,n,l,q=search(d,z,row.score)
   rows.append([city,year,draw,st,row.policy,row.score,v,u,u-v,(u-v)/max(1,u),n,l,q,time.perf_counter()-start])
 return rows
if __name__=='__main__':
 df=pd.read_csv('archive.csv',usecols=['city','year','draw','start','design','policy','score'])
 df=df[(df.design==0)&df.policy.str.startswith('open')]
 tasks=[(s,df[(df.city==s[0])&(df.year==s[1])]) for s in inventory(sys.argv[1:])]
 with ProcessPoolExecutor(5) as pool:rows=sum(pool.map(run,tasks),[])
 a=pd.DataFrame(rows,columns='city year draw start policy prior lower upper gap relative nodes leaves frontier seconds'.split())
 a.to_csv('certificates.csv',index=False)
 print(len(a),(a.lower>a.prior+1e-7).sum(),a.groupby(['policy','start']).relative.mean())
