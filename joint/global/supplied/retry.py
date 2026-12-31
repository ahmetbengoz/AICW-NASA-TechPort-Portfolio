import pandas as pd,time
import independent_milp_retry as r
import global_check as gc
from pathlib import Path
p=Path(__file__).parent;a=pd.read_csv(p/'independent_milp_results.csv');rows=[]
for row in a[~a.closed].itertuples():
 H=row.H;P=row.J//H;d=gc.instance(row.seed,H=H,P=P,nrange=(15,30) if row.tier=='medium' else (35,60),pilot=24 if row.tier=='medium' else 60)
 if row.tier=='large':d.update(ct=2.,cf=1.,B=max(1,H//2),eps=.08,a=1.)
 model=r.Model(d,row.mode);lo,up,calls,timed,ts=model.solve(seconds=5.,nodes=200,seed_lower=row.reference if row.tier=='large' else 0.)
 assert up+1e-5>=row.reference
 if row.tier!='large':assert lo<=row.reference+1e-5
 ans=dict(tier=row.tier,seed=row.seed,mode=row.mode,reference=row.reference,independent_lower=lo,upper=up,combined_lower=max(lo,row.reference),closed=up-max(lo,row.reference)<=1e-5,calls=calls,timed=timed,seconds=ts);print(ans,flush=True);rows.append(ans)
 pd.DataFrame(rows).to_csv(p/'milp_retry_results.csv',index=False)
