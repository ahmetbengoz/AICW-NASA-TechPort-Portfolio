"""Replan at known cancellation fractions by positive rescaling (unit access price)."""
from engine import *
def block(arg):
 (city,year,fs),first=arg
 data=[read_block(f,city) for f in fs]
 anchor=np.array([i for f in fs for i in selected(f)])
 rows=[]
 for draw in range(first,first+5):
  d,(archive,y)=split(data,draw,city,year,anchor)
  d.price=1;d.eps=.01;d.delta=.10;d.B=math.ceil(.2*d.k)
  d.beta=np.minimum(1,np.sqrt(log(2*d.J/d.delta)/(2*(d.T-d.n))))
  d.ct=d.cf=100
  Astar,Y,Q,_=completion(d,y)
  assert Y is not None
  for q in [.1,.25,.5]:
   d.ct=d.cf=100/q
   plans,_,_=solve(d,None)
   for name in ['open_calibrated','open_fixed','menu_fixed','shortcut']:
    plan,score,_=plans[name];M=A=0;ok=error=False;gain=0
    if plan:
     x,m,a,act,*_=plan
     M=m.sum();A=q*act
     ok=verify(d,x,m,a,archive)[0]<=d.eps+1e-12
     error=ok and (d.R-x)@y/d.k>d.eps+1e-12
     if ok:gain=q*(d.N-M)-A+Astar
     assert q*(d.N-M)>A-1e-7
    rows.append([city,year,draw,q,name,plan is not None,M,A,ok,error,q*score,100*gain/(d.N+Astar)])
 return rows
if __name__=='__main__':
 tasks=[(s,j) for j in range(0,100,5) for s in inventory(sys.argv[1:]) if s[0]!='zabrze']
 with ProcessPoolExecutor(5) as pool:rows=sum(pool.map(block,tasks),[])
 a=pd.DataFrame(rows,columns='city year draw q policy attempted M action early error score saving'.split())
 assert len(a)==7200
 a.to_csv('repriced.csv',index=False)
 b=a.groupby(['policy','q']).agg({'attempted':'sum','early':'sum','error':'sum','saving':'mean'})
 b.to_csv('reprice_summary.csv');print(b)
