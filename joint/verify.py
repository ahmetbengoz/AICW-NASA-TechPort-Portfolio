from itertools import product
from run import allocate,np
from math import log
import pandas as pd
rng=np.random.default_rng(95)
for iteration in range(1000):
    n=rng.integers(1,9,size=3);w=rng.integers(0,6,size=3)
    budget=rng.random()*10
    m=allocate(w,n,budget)
    def v(x):return (w*w*(1/np.maximum(x,1)-1/n)).sum()
    assert v(m)<=budget+1e-10
    assert sum(m)==min(sum(x) for x in product(*(range(1,r+1) if a else [0] for r,a in zip(n,w))) if v(x)<=budget)
print('1000 exhaustive allocation checks passed')
a=pd.read_csv('results.csv')
b=a.query('tol==.01 & price==100 & ratio==1 & reserve==.5 & cap==.2')
assert (b.groupby('policy').size()==800).all()
assert not (a.query('passflag==1').upper>a.query('passflag==1').tol+1e-10).any()
assert (a.query('passflag==0').cost==a.query('passflag==0').full).all()
assert (a.query('passflag==1').cost==a.query('passflag==1').eval('sample+price*(t+ratio*(t+s))')).all()
print('Accounting checks passed')
