from engine import *
import itertools as it
from supplied import global_check as gc
def independent(d):
 # Cartesian finite alternatives, no use of prototype metrics or prefix pruning
 start=time.perf_counter();R=d['R'];X0=d['X0'];k=len(R);n=np.array(d['n']);T=np.array(d['T']);N=sum(n)
 groups=list(map(set,d['groups']));candidates=[];options=0
 for vec in it.combinations(d['score'],k):
  x=set(vec);t=sum(abs(len(x&g)-len(X0&g)) for g in groups)//2
  if t>d['B']:continue
  cost=t*d['ct']+len(x-X0)*d['cf']
  W=np.array([sum(min(d['L'][h],len(diff&g)) for diff in (R-x,x-R)) for h,g in enumerate(groups)])
  a=(W*n/(k*T))**2*(.5+1/n)
  b=sum(len((x^R)&g)*d['beta'][h] for h,g in enumerate(groups))/k
  gap=d['eps']+sum(d['score'][i]*((i in x)-(i in R)) for i in d['score'])/k
  ms=np.array(list(it.product(*[range(1,y+1) if z>0 else [0] for y,z in zip(n,W)])))
  V=(1/ms.clip(1)-1/n)@a;M=ms.sum(1);D=N-cost-M;P=(d['a']-1)*M
  r=np.sqrt(np.log(20)*V)
  vals=[np.where(r<=.5*gap+1e-12,D-P,0)]
  for g in (gap,gap-b):
   p=np.where(V==0,float(g>=-1e-12),-np.expm1(-np.maximum(0,g-r)**2/np.maximum(V,1e-30)))
   vals.append(p*D-P)
  candidates.append(np.array(vals).max(axis=1));options+=len(M)
 A=np.vstack([[0,0,0],candidates]);out=[]
 for j,mode in enumerate(['fixed','scenario','calibrated']):
  t0=time.perf_counter()
  res=milp(-A[:,j],integrality=np.ones(len(A)),constraints=LinearConstraint(np.ones(len(A)),1,1),options={'mip_rel_gap':0})
  t1=time.perf_counter()
  assert res.success and abs(-res.fun-A[:,j].max())<1e-8
  val,leaves,nodes=gc.solve(d,mode)
  assert abs(-res.fun-val[0])<1e-8
  out.append([mode,val[0],-res.fun,options,nodes,leaves,t1-t0,time.perf_counter()-t1])
 return out
if __name__=='__main__':
 rows=[]
 for seed in range(62000,62120):
  rows.extend([[seed]+v for v in independent(gc.instance(seed))])
 for i,spec in enumerate(inventory(sys.argv[1:])[-2:]):
  city,year,files=spec
  fs=sorted(files,key=lambda f:(int(f.read_text().split('num_votes;')[1].splitlines()[0]),f.name))[:2]
  data=[read_block(f,city) for f in fs]
  d,hold=split(data,0,city,year,None)
  I=np.arange(d.J)
  q=dict(groups=[list(I[d.g==h]) for h in range(2)],n=d.n.tolist(),T=d.T.tolist(),L=[1,1],score=dict(enumerate(d.z)),X0=set(I[d.X>0]),R=set(I[d.R>0]),B=1,ct=5,cf=5,a=1,eps=.01,beta=np.minimum(1,np.sqrt(log(2*d.J/.1)/(2*(d.T-d.n)))))
  rows.extend([[year]+v for v in independent(q)])
 pd.DataFrame(rows,columns='seed mode bb highs options nodes leaves highs_s bb_s'.split()).to_csv('oracle.csv',index=False)
 print(len(rows),rows[-6:])
