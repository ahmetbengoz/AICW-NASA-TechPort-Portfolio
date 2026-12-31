"""Exact one-stratum size and power, via the hypergeometric distribution."""
import numpy as np,pandas as pd
from scipy.stats import hypergeom
out=[]
for n in [100,1000,10000]:
 for m in sorted(set([10,n//4,n//2,9*n//10,n])):
  for refined in [0,1]:
   radius=np.sqrt(np.log(20)*(1/m-1/n)*((1+2/n)/2 if refined else 1))
   for cutoff in [.1,.25,.5,.75,.9]:
    for delta in [1/n,-.05,-.1]:
     count=round(n*(cutoff+delta))
     crit=int(np.floor(m*(cutoff-radius)+1e-10))
     prob=hypergeom.cdf(crit,n,count,m)
     out.append([n,m,refined,cutoff,count,delta,crit,prob])
a=pd.DataFrame(out,columns='N m refined cutoff count shift critical probability'.split())
assert a.query('shift>0').probability.max()<=.05
print(a.query('shift>0').groupby('refined').probability.max())
print(a.query('N==1000 & m==500 & cutoff==.5'))
a.to_csv('boundary.csv',index=False)
