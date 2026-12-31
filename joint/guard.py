"""Guaranteed workload gate, coupled postprocessing. No additional tests."""
import pandas as pd,numpy as np
d=pd.read_csv('results.csv')
z=d.query('tol==.01 & price==100 & ratio==1 & reserve==.5').copy()
z['action']=100*(2*z.t+z.s)
z['go']=z.forecast.notna() & (z['sample']+z.action<z.left)
z['early']=z.go & z.passflag.eq(1)
z['net']=np.where(z.early,z.full-z.cost,0)
z['safe']=np.where(z.early,z.left-z.cost,0)
z['prop']=z.net/z.full
z['mix']=z.early & z.mixed.eq(1)
z['without']=np.where(z.early,z.left-z['sample'],0)
z['fraction']=z.without/z.left
z['premium']=z.without-z.net
z['totalratio']=z.net/(z.full+z.total-z.left)
def tab(x,cols,file):
 a=x.groupby(cols).agg(go=('go','sum'),early=('early','sum'),mixed=('mix','sum'),savings=('net','mean'),guaranteed=('safe','mean'),reads=('fraction','mean'),relative=('prop','mean'),allcost=('totalratio','mean'),premium=('premium','mean'))
 a.round(6).to_csv(file+'.csv')
 print(a.round(4).to_string())
tab(z.query('cap==.2'),['policy'],'policies')
tab(z.query('policy=="joint"'),['cap'],'limits')
tab(z.query('policy=="joint" & cap==.2'),['city','year'],'editions')
a=z.query('cap==.2').pivot(index=['city','year','draw'],columns='policy',values='net')
print((a.rsub(a.joint,axis=0)>0).sum(),(a.rsub(a.joint,axis=0)<0).sum())
x=z.query('policy=="joint" & cap==.2')
print('cost',x.full.mean()-x.net.mean(),'break even',x.premium.sum()/x.without.sum(),'coverage of attempt',x.go.sum())
assert (z.net>=0).all()
x=x.copy()
for r in [1,2,3,4,6,10,20]:
    take=x.go & (r*x['sample']+x.action<x.left)
    gain=np.where(take,np.where(x.early,x.net,0)-(r-1)*x['sample'],0)
    print(r,take.sum(),(x.early&take).sum(),gain.mean(),sum(gain<0))
print('no gate',x['sample'][x.go].sum(),x.net.sum())
print('margin',a.marginfirst.mean(),(a.joint-a.marginfirst).min(),(a.joint-a.marginfirst).max())
print('variation')
j=d.query('policy=="joint" & cap==.2').copy()
j['m']=j['sample']+j.price*(j.t+j.ratio*(j.t+j.s))
j['save']=np.where((j.m<j.left)&(j.passflag==1),(j.full-j.m)/j.full,0)
print(j.groupby(['tol','price','ratio','reserve']).save.mean().round(4))
