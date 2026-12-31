"""Fixed replay paths; vary only the share of remaining work actually cancelled."""
import pandas as pd
import numpy as np
x=pd.read_csv('archive.csv').query('design==0').copy()
x['avoid']=np.where(x.early,x.N-x.M,0.)
x['net_action']=x.F-x.N-x.action-x.premium
assert np.allclose(x.avoid+x.net_action,x.F-x.cost)
rows=[]
for (s,p),a in x.groupby(['start','policy']):
 b=(a.avoid/a.F).mean();h=(a.net_action/a.F).mean()
 for q in [0,.1,.25,.5,.75,1]:
  v=100*(a.avoid*q+a.net_action)/a.F
  rows.append([s,p,q,v.mean(),v.min(),sum(v< -1e-9),-h/b if b>0 else None])
r=pd.DataFrame(rows,columns='start policy fraction mean worst losses zero'.split())
r.to_csv('avoidable.csv',index=False)
print(r.query('policy in ["open_fixed","open_calibrated","margin"] and fraction in [0,.25,1]').round(4).to_string(index=False))
