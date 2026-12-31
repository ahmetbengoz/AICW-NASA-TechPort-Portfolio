from engine import *
a=pd.read_csv('archive.csv')
assert len(a)==1526*15,len(a)
assert np.allclose(a.cost,a.action+a.reads+a.premium)
assert np.allclose(a.total,a.pilot+a.cost)
assert ((a.F<=a.FM+1e-8)|~a.menu_pass).all()
assert (a.M==a.m.map(lambda s:sum(map(int,s.split(':'))))).all()
assert not (a.false & ~a.early).any()
a['saving']=100*(1-a.cost/a.F);a['allin']=100*(1-a.total/(a.pilot+a.F))
a['elig']=a.attempt & (a.attemptloss>a.eps+1e-12)
a['rr']=a.regret*100
a['unmet']=~a.delivered|a.false
a['miss']=a.attempt&~a.early
a['gaprel']=a.gap/a.upper.clip(lower=1)
a['proven']=a.gap<=1e-7
a['adj']=a.attempt & (a.M>0)
k=['city','year','draw','start','design']
for z in ['fixed','scenario','calibrated']:
 t=a[a.policy.str.endswith('_'+z)].pivot(index=k,columns='policy',values='score')
 assert (t['open_'+z]>=t['menu_'+z]-1e-7).all()
def stats(df,keys,path):
 g=df.groupby(keys)
 b=g.agg(n=('F','size'),mean=('saving','mean'),median=('saving','median'),worst=('saving','min'),p90=('saving',lambda x:x.quantile(.9)),p95=('saving',lambda x:x.quantile(.95)),allin=('allin','mean'),attempt=('attempt','sum'),early=('early','sum'),identity=('identity','sum'),failed=('miss','sum'),unmet=('unmet','sum'),badtries=('elig','sum'),errors=('false','sum'),regret=('rr','mean'),p95regret=('rr',lambda x:x.quantile(.95)),M=('M','mean'),gap=('gaprel','mean'),cert=('proven','sum'))
 b['pooled']=100*(1-g.cost.sum()/g.F.sum())
 b.to_csv(path+'.csv');return b
x=a.query('design==0').copy()
b=stats(x,['start','policy'],'main')
stats(x,['city','year','start','policy'],'year')
stats(x[~x.auth],['start','policy'],'ineligible')
stats(a.query('draw==0'),['design','start','policy'],'grid')
print(b.loc[(slice(None),['complete','open_fixed','open_scenario','open_calibrated','margin','menu_fixed','menu_calibrated']),['mean','allin','attempt','early','identity','unmet','badtries','regret','gap','cert']].round(4).to_string())
print(x.query('policy=="complete"').groupby('start')[['auth','feasible','menu_pass']].sum())
pairs=[]
for st,t in x.groupby('start'):
 for z in ['fixed','scenario','calibrated']:
  w=t[t.policy.str.endswith('_'+z)].pivot(index=k,columns='policy',values='saving')
  diff=w['open_'+z]-w['menu_'+z]
  pairs.append([st,z,diff.mean(),diff.min(),diff.max(),sum(diff>1e-8),sum(diff<-1e-8),sum(abs(diff)<=1e-8)])
pd.DataFrame(pairs,columns='start mode mean worst best win loss tie'.split()).to_csv('pairs.csv',index=False)
print(pairs)
v=[]
for test in ['basic','refined','eb']:
 good=a.attempt&(a[test]<=a.eps+1e-12)
 u=a.copy();u['pass1']=good;u['err']=good&a.elig;u['save']=100*(1-(np.where(good,100*0+a.t*a.ct+a.r*a.cf+a.M,a.F)+a.premium)/a.F)
 q=u.groupby(['design','start','policy']).agg(attempt=('attempt','sum'),early=('pass1','sum'),errors=('err','sum'),badtries=('elig','sum'),saving=('save','mean'));q['test']=test;v.append(q)
pd.concat(v).to_csv('verification.csv')
