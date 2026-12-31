import pandas as pd,numpy as np
x=pd.read_csv('extended.csv')
assert len(x)==50400 and not x.duplicated(['city','year','draw','price','cap','policy','anchor','sharp']).any()
x['act']=x.price*(2*x.t+x.s)
x['try1']=x.forecast.notna()&(x['sample']+x.act<x.left)
x['pass1']=x.try1 & x.passflag.eq(1)
x['paid']=np.where(x.pass1,x.cost,x.full)
x['save']=100*(1-x.paid/x.full)
x['allin']=x['save']*x.full/(x.full+x.total-x.left)
assert x.paid.le(x.full).all()
assert x.loc[x.try1,'error'].sum()==0
idx=['city','year','draw','anchor','sharp','price','cap']
z=x.pivot(index=idx,columns='policy',values='save')
z['gap']=z.joint-z.marginfirst
p=z.groupby(['anchor','sharp','price','cap']).mean()
print(p.round(3))
p.to_csv('matched.csv')
a=x.query('price==100 & cap==.2')
print(a.groupby(['anchor','sharp','policy']).agg({'save':'mean','pass1':'sum','allin':'mean','try1':'sum'}))
b=a.query('sharp==1').groupby(['anchor','city','year','policy']).agg({'k':'first','save':'mean','pass1':'sum','try1':'sum'})
print(b.round(2).to_string())
b.to_csv('places.csv')
for i in (0,1):
 y=z.query('price==100 & cap==.2 & sharp==1 & anchor==@i')
 print(i,(y.gap>0).sum(),(y.gap<0).sum(),y.gap.min(),y.gap.max())
w=a.query('anchor==1 & sharp==1')
assert w.pass1.all() and (w['sample']>0).all()
def diff(v):
 p=w.pivot(index=['city','year','draw'],columns='policy',values=v)
 return p.joint-p.marginfirst
m=diff('sample');c=-diff('paid');f=w.query('policy=="joint"').set_index(['city','year','draw']).full
print('breaks pooled, normalised',1+c.sum()/m.sum(),1+(c/f).sum()/(m/f).sum())
print('difference by price')
o=[]
for r in [1,2,3,4,6,10]:
 u=w.copy()
 u['net']=np.where(u.act+r*u['sample']<u.left,(u.full-u.cost-(r-1)*u['sample'])/u.full*100,0)
 v=u.groupby('policy').net.mean()
 o.append([r,v.joint,v.marginfirst,v.joint-v.marginfirst])
print(o)
pd.DataFrame(o,columns=['price','joint','margin','gap']).to_csv('access.csv',index=False)
print(w.groupby('policy')[['sample','t','s','actual','paid','full']].mean())
old=pd.read_csv('results.csv').query('price==100 & ratio==1 & reserve==.5 & tol==.01 & cap==.2 & policy in ["joint","marginfirst"]')
keys=['city','year','draw','policy']
for k in ['cost','full','sample','passflag']:
 assert old.set_index(keys)[k].sort_index().equals(a.query('anchor==0 & sharp==0').set_index(keys)[k].sort_index())
# Reprice action charges and completion at 100, retaining the selections made at 25.
for anchor in [0,1]:
 b=x.query('price==25 & cap==.2 & sharp==1 & anchor==@anchor').copy()
 b['gate']=4*(b.act+b['sample'])<b.left
 b['use']=b.gate&b.forecast.notna()
 b['paid4']=np.where(b.use & b.passflag.eq(1),4*b.cost,b.left+4*(b.full-b.left)+np.where(b.use,3*b['sample'],0))
 b['save4']=100*(1-b.paid4/(b.left+4*(b.full-b.left)))
 print(anchor,b.groupby('policy').agg({'save4':'mean','use':'sum','passflag':'sum'}))
# Verify the reference dates and vote counts reported by the district centre.
# Source: https://cps.um.warszawa.pl/aktualnosc-119-budzet_obywatelski_znamy_wyniki.html
import sys,csv
from pathlib import Path
if len(sys.argv)>1:
 f=Path(sys.argv[1])/'poland_warszawa_2023_srodmiescie.pb'
 tab=csv.DictReader(f.read_text().split('PROJECTS\n')[1].split('VOTES\n')[0].splitlines(),delimiter=';')
 assert {r['project_id']:int(r['votes']) for r in tab if r['project_id'] in ['1210','1319','728'] and r['selected']=='1'}=={'1210':1308,'1319':730,'728':523}
