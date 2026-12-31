"""Optimise a lower bound on expected savings over a finite catalogue of audit plans.
Catalogue is the joint minimiser for each reserve (plus completion), not all lists.
No costs or outcomes from the validation stage influence the minimisation.
"""
import pandas as pd,numpy as np
a=pd.read_csv('results.csv').query('policy=="joint" & tol==.01 & cap==.2 & ratio==1 & price==100').copy()
a['A']=100*(2*a.t+a.s)
a['m']=a['sample']
a['gap']=.01-a.forecast
a['key']=a.city+'-'+a.year.astype(str)+'-'+a.draw.astype(str)
assert len(a)==2400
rows=[]
for price in [1,2,4,6,10]:
    for bias in [0,.001,.0025,.005]:
        r=a.reserve*a.gap
        h=(a.gap-bias-r).clip(lower=0)
        p=1-np.exp(-np.log(20)*(h/r.where(r>0))**2)
        a['floor']=p.fillna(0)*(a.left-a.m-a.A)-(price-1)*a.m
        x=a.loc[a.groupby('key').floor.idxmax()]
        x=x[x.floor>0]
        gain=(x.full-x.cost)-(price-1)*x.m
        rows.append([price,bias,len(x),x.passflag.sum(),sum(gain<0),x.floor.sum()/800,gain.sum()/800,(x.actual>x.forecast+bias).sum(),*(sum(x.reserve==f) for f in [.25,.5,1])])
b=pd.DataFrame(rows,columns='premium bias attempt early negative floor realized envelope_violations quarter half one'.split())
b.to_csv('frontier.csv',index=False)
print(b.round(1).to_string(index=False))
