from engine import *
from supplied import global_check as gc
from certify import search
import itertools
def mock(d):
 g=np.concatenate([np.repeat(h,len(j)) for h,j in enumerate(d['groups'])]);J=len(g);H=len(set(g));T=np.array(d['T']);n=np.array(d['n'])
 return NS(n=n,T=T,H=H,J=J,g=g,N=n.sum(),G=np.eye(H)[g].T,k=len(d['R']),q=np.bincount(g[list(d['X0'])],minlength=H),ids=np.arange(J),z=np.array(list(d['score'].values())),beta=np.array(d['beta']),X=np.isin(np.arange(J),list(d['X0'])).astype(int),R=np.isin(np.arange(J),list(d['R'])).astype(int),B=d['B'],eps=d['eps'],ct=d['ct'],cf=d['cf'],price=d['a'],L=np.array(d['L']))
for seed in range(62000,62120):
 d=gc.instance(seed);v=mock(d)
 for i,mode in enumerate(['fixed','scenario','calibrated']):
  answer=gc.solve(d,mode)[0][0]
  for limit in [2,100000]:
   a,b,*_=search(v,i,0,limit)
   assert a<=answer+1e-7 and b>=answer-1e-7 and (limit==2 or abs(a-answer)<1e-7),(seed,mode,answer,a,b)
print('360 full and 360 interrupted searches verified')
x=NS(R=np.array([1,0]),g=np.array([0,0]),k=1,z=np.array([.7,.2]),n=np.array([0]),T=np.array([10]),L=1)
assert np.isclose(verify(x,np.array([0,1]),np.array([0]),np.zeros(1),[None])[0],.5)
assert eb(1,1,0,1,0)==0
for g in [0,.02]:
 u,m=optimize(np.array([1]),np.array([[1.],[0.]]),np.array([g,g]),np.zeros(2),np.zeros(2),1,.01)
 assert (u==0).all() if g>.01 else (u[1,:3]==1).all()
print('full pilot, singleton, identity and impossible slack passed')
