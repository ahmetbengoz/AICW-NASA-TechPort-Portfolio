from engine import *
from scipy.stats import hypergeom
rows=[]
for n in [100,1000,10000]:
 for m in [10,n//4,n//2,9*n//10,n]:
  for cut in [.1,.25,.5,.75,.9]:
   for shift in [1/n,-.05,-.10]:
    K=round(n*(cut+shift));xs=np.arange(max(0,m-n+K),min(m,K)+1)
    pr=hypergeom.pmf(xs,n,K,m);u=xs/m
    upper=u+np.array([eb(n,m,math.sqrt(max(0,p*(1-p))),1,1) for p in u])
    rows.append([n,m,cut,shift,float(pr[upper<=cut+1e-12].sum())])
a=pd.DataFrame(rows,columns='n m cutoff shift eb'.split());a.to_csv('exactEB.csv',index=False)
assert a.query('shift>0').eb.max()<=.05
rng=np.random.default_rng(193711);rows=[]
for tag,weights in [('balanced',[.5,.5]),('unequal',[.95,.05])]:
 for typ,probs in [('rare',[.01,.98,.01]),('constant',[0,1,0]),('polar',[.5,0,.5]),('skew',[.15,.8,.05])]:
  for n,m in [(1000,100),(10000,2500)]:
   P=20000;hat=np.zeros(P);B=np.zeros(P);V=0
   for w in weights:
    counts=(n*np.array(probs)).round().astype(int)
    a,b,c=rng.multivariate_hypergeometric(counts,m,size=P).T
    z=(c-a)/m;sd=np.sqrt(np.maximum(0,(a+c)/m-z*z));hat+=w*z
    B+=w*np.array([eb(n,m,v,2,2) for v in sd]);V+=(2*w)**2*(1/m-1/n)
   for shift in [-.001,.03,.12]:
    cutoff=probs[2]-probs[0]+shift
    for method,r in [('basic',np.sqrt(log(20)*V)),('refined',np.sqrt(log(20)*V*(1+2/n)/2)),('EB',B)]:
     p=np.mean(hat+r<=cutoff);z=1.96
     center=(p+z*z/2/P)/(1+z*z/P);half=z*np.sqrt(p*(1-p)/P+z*z/4/P/P)/(1+z*z/P)
     rows.append([tag,typ,n,m,shift,method,P,p,center-half,center+half])
s=pd.DataFrame(rows,columns='weights distribution n m slack method draws passrate lo hi'.split())
s.to_csv('stress.csv',index=False)
print(s.groupby(['slack','method']).passrate.mean())
print(pd.read_csv('exactEB.csv').groupby('shift').eb.max())
