"""Refine all 1,680 already-verified full-space certificates without reselecting from holdout."""
from engine import *
from hetero_refine import refine
def one(args):
 (city,year,fs),old=args
 data=[read_block(f,city) for f in fs];rows=[]
 for (draw,start),g in old.groupby(['draw','start']):
  anchor=np.array([i for f in fs for i in selected(f)]) if start=='recorded' else None
  d,_=split(data,draw,city,year,anchor);d.eps=.01;d.ct=d.cf=100;d.delta=.1;d.B=math.ceil(.2*d.k);d.beta=np.minimum(1,np.sqrt(log(2*d.J/d.delta)/(2*(d.T-d.n))))
  order=np.argsort(np.argsort(d.n,kind='stable'),kind='stable')%3
  for r in g.itertuples():
   q0,price=(.25,[1.,48/31,61/31]) if r.scenario=='mixed_access_q0.25' else (.5,[1.,73/56,86/56])
   q=q0*np.array([.5,.75,1.])[order];pr=np.array(price)[order]-1;f=np.array([0.,5.,10.])[order]
   z=['fixed','scenario','calibrated'].index(r.mode);t0=time.perf_counter()
   U,n=refine(d,q,pr,f,z,r.score,r.global_upper,budget=24)
   assert U>=r.score-1e-5 and U<=r.global_upper+1e-5,(r,U)
   rows.append(dict(city=city,year=year,draw=draw,start=start,scenario=r.scenario,mode=r.mode,score=r.score,old_upper=r.global_upper,refined_upper=U,calls=n,seconds=time.perf_counter()-t0))
 return rows
if __name__=='__main__':
 old=pd.read_csv('prior/final_bounds_full.csv');assert len(old)==1680
 specs=inventory(sys.argv[1:]);assert json.loads(Path('prior/inputs.json').read_text())==json.loads(Path('inputs.json').read_text())
 tasks=[]
 for s in specs:
  g=old[(old.city==s[0])&(old.year==s[1])]
  for i in range(0,20,5):tasks.append((s,g[g.draw.between(i,i+4)]))
 with ProcessPoolExecutor(5) as pool:
  rows=[]
  for rr in pool.map(one,tasks):rows+=rr;print(len(rows),flush=True)
 x=pd.DataFrame(rows);assert len(x)==1680 and not x.duplicated(['city','year','draw','start','scenario','mode']).any()
 x.to_csv('refined_full.csv',index=False)
 print(x.groupby(['start','scenario','mode']).agg(old=('old_upper','mean'),refined=('refined_upper','mean'),seconds=('seconds','mean')).to_string())
