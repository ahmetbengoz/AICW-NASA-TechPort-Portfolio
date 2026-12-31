from engine import *
def work(args):
 (city,y,fs),tab=args
 data=[read_block(f,city) for f in fs]
 x=np.array([i for file in fs for i in selected(file)])
 out=[]
 for draw,r in tab.groupby('draw'):
  d,_=split(data,draw,city,y,x)
  d.eps=.01;d.B=math.ceil(.2*d.k);d.ct=d.cf=100
  beta=np.minimum(1,np.sqrt(log(2*d.J/.10)/(2*(d.T-d.n))))
  for cal in [False,True]:
   start=time.perf_counter();v=d.z+cal*(2*d.R-1)*beta[d.g]
   A,Y,_,nodes=completion(d,v)
   for row in r.iterrows():
    z=row[1]
    if cal!=(z.policy=='open_calibrated'):continue
    U=min(z.upper,d.N-A) if Y is not None else 0
    assert U>=z.lower-1e-7
    out.append([city,y,draw,z.policy,z.lower,U,U-z.lower,(U-z.lower)/max(1,U),nodes,time.perf_counter()-start])
 return out
if __name__=='__main__':
 a=pd.read_csv('certificates.csv').query('start=="recorded"')
 tasks=[(s,a[(a.city==s[0])&(a.year==s[1])]) for s in inventory(sys.argv[1:]) if s[0]!='zabrze']
 with ProcessPoolExecutor(5) as pool:rows=sum(pool.map(work,tasks),[])
 z=pd.DataFrame(rows,columns='city year draw policy lower upper gap relative nodes seconds'.split())
 z.to_csv('tight.csv',index=False)
 print(z.groupby('policy').relative.describe())
