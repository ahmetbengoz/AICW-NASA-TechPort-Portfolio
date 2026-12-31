"""Combine independent valid lower/upper bounds for identical instances."""
from pathlib import Path
import pandas as pd
p=Path(__file__).parent
keys=['tier','seed','mode']
a=pd.read_csv(p/'independent_milp_results.csv')
b=pd.read_csv(p/'milp_retry_results.csv')[keys+['independent_lower','upper']].rename(columns={'independent_lower':'retry_lower','upper':'retry_upper'})
c=pd.concat([pd.read_csv(p/f'conic_{x}.csv') for x in ['small_medium','large']])[keys+['independent_lower','upper']].rename(columns={'independent_lower':'cone_lower','upper':'cone_upper'})
a=a.merge(b,on=keys,how='left',validate='one_to_one').merge(c,on=keys,how='left',validate='one_to_one')
a['lower']=a[['milp_lower','retry_lower','cone_lower']].max(axis=1)
a['cert_upper']=a[['milp_upper','retry_upper','cone_upper']].min(axis=1)
a['combined_lower_final']=a[['reference','lower']].max(axis=1)
a['gap']=100*(a.cert_upper-a.combined_lower_final).clip(lower=0)/a.cert_upper.clip(lower=1)
a['closed_final']=(a.cert_upper-a.combined_lower_final)<=1e-5
assert (a.cert_upper-a.combined_lower_final>=-1e-5).all()
assert len(a)==27
print(a.groupby('tier').closed_final.agg(['sum','count']))
a.to_csv(p/'solver_combined.csv',index=False)
