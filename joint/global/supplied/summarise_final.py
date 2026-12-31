"""Independent audit and descriptive matched comparisons of final CI outputs.
Run: python summarise_final.py FINAL_CI PREVIOUS_VERIFIED_CSV OUTPUT_DIR [REFINE_CI]
"""
from pathlib import Path
import sys,hashlib,json
import numpy as np,pandas as pd
p=Path(sys.argv[1]);prev=Path(sys.argv[2]);out=Path(sys.argv[3]);out.mkdir(parents=True,exist_ok=True)
def verify(root,manifest):
 files=[]
 for line in (root/manifest).read_text().splitlines():
  h,f=line.split();assert hashlib.sha256((root/f).read_bytes()).hexdigest()==h,(manifest,f);files.append(f)
 return files
files=verify(p,'FINAL_SHA256SUMS');x=pd.read_csv(p/'final_full.csv');b=pd.read_csv(p/'final_bounds_full.csv');old=pd.read_csv(prev);old=old[old.policy=='expanded'];k=['city','year','draw','start','scenario','mode'];assert len(x)==23520 and len(b)==1680 and not x.duplicated(k+['policy']).any() and not b.duplicated(k).any();assert x.groupby(k).size().eq(14).all()
assert np.allclose(x.saving,100*(1-x.cost/x.completion));assert (x.t+x.s==x.r).all();assert (x.action==100*(x.t+x.r)).all();assert (x.m.str.split(':').apply(lambda z:sum(map(int,z)))==x.reads).all();assert not (x.early&~x.attempt).any();assert not x.error.any();assert (x[x.policy=='completion'].saving==0).all();assert (x.loc[~x.early,'cost']>=x.loc[~x.early,'completion']-1e-8).all()
for pol in ['a000','a001','a010','a011']:assert (x[x.policy==pol].t==0).all()
for pol in ['a000','a001','a100','a101']:assert (x[x.policy==pol].s==0).all()
ss=x.pivot(index=k,columns='policy',values='score');sv=x.pivot(index=k,columns='policy',values='saving');fa=x.pivot(index=k,columns='policy',values='completion');assert np.allclose(fa,fa[['a111']].values)
for T in range(2):
 for S in range(2):
  for O in range(2):
   i=f'a{T}{S}{O}'
   for j in [f'a1{S}{O}',f'a{T}1{O}',f'a{T}{S}1']:
    assert (ss[j]>=ss[i]-1e-5).all(),(i,j)
for pol in ['menu','margin','shortcut','fee','old_expanded','completion']:assert (ss.a111>=ss[pol]-1e-5).all()
# Same old expanded incumbent and verification as in previous ledger.
c=x[x.policy=='old_expanded'].merge(old[k+['score','saving','early','error','reads']],on=k,suffixes=('','_old'),validate='one_to_one');assert len(c)==1680
for v in ['score','saving','reads','early','error']:assert np.allclose(c[v],c[v+'_old'],atol=1e-6),(v,(c[v]-c[v+'_old']).abs().max())
x['negative']=x.saving<-1e-8;x['plan_pct']=100*x.score/x.completion
summ=x.groupby(['start','scenario','mode','policy']).agg(n=('score','size'),saving=('saving','mean'),allin=('allin_saving','mean'),worst=('saving','min'),plan_pct=('plan_pct','mean'),attempt=('attempt','sum'),early=('early','sum'),negative=('negative','sum'),error=('error','sum'),t=('t','mean'),s=('s','mean'),r=('r','mean'),reads=('reads','mean'),regret_pp=('regret',lambda a:100*a.mean())).reset_index();summ.to_csv(out/'policy_summary.csv',index=False)
# Planning contrasts (normalized to common post-pilot completion cost) and observed saving contrasts.
pv=100*ss/fa
inter=[]
for name,d in [('planning',pv),('realised',sv)]:
 z=pd.DataFrame(index=d.index)
 z['transfer_only']=d.a101-d.a001;z['local_only']=d.a011-d.a001
 z['joint_transfer_local']=d.a111-d.a001
 z['transfer_local_interaction']=d.a111-d.a101-d.a011+d.a001
 z['optimized_sampling_given_revision']=d.a111-d.a110
 z['three_way']=d.a111-d.a110-d.a101-d.a011+d.a100+d.a010+d.a001-d.a000
 z['all_vs_inactive']=d.a111-d.a000
 z=z.reset_index();z['metric']=name;inter.append(z)
i=pd.concat(inter,ignore_index=True);i.to_csv(out/'factorial_contrasts.csv',index=False);i.groupby(['start','scenario','mode','metric'])[[c for c in i if c not in k+['metric']]].mean().to_csv(out/'factorial_contrast_summary.csv')
pairs=[]
for pol in ['menu','margin','shortcut','fee','a110','a101','a011','old_expanded']:
 for name,tab in [('planning',pv),('realised',sv)]:
  z=(tab.a111-tab[pol]).rename('delta').reset_index();z['baseline']=pol;z['metric']=name;pairs.append(z)
pairs=pd.concat(pairs);pairs['win']=pairs.delta>1e-8;pairs['loss']=pairs.delta<-1e-8;pairs['tie']=~(pairs.win|pairs.loss);pairs.to_csv(out/'paired_differences.csv',index=False);pairs.groupby(['start','scenario','mode','metric','baseline']).agg(n=('delta','size'),mean=('delta','mean'),min=('delta','min'),max=('delta','max'),win=('win','sum'),loss=('loss','sum'),tie=('tie','sum')).reset_index().to_csv(out/'paired_summary.csv',index=False)
# Full-space bound intersection; earlier homogeneous certificate is valid for the same objectives.
z=b.merge(old[k+['score','tight_global_upper','global_gap_pct','candidate_gap_pct']],on=k,suffixes=('','_old'),validate='one_to_one');assert (z.score>=z.score_old-1e-5).all() and (z.score<=z.tight_global_upper+1e-5).all() and (z.score<=z.global_upper+1e-5).all();z['coarse_upper']=np.minimum(z.global_upper,z.tight_global_upper);z['upper']=z.coarse_upper
ref_files=[]
if len(sys.argv)>4:
 rp=Path(sys.argv[4]);ref_files=verify(rp,'REFINE_SHA256SUMS');r=pd.read_csv(rp/'refined_full.csv');assert len(r)==1680 and not r.duplicated(k).any();z=z.merge(r[k+['score','old_upper','refined_upper','calls','seconds']],on=k,suffixes=('','_ref'),validate='one_to_one');assert np.allclose(z.score,z.score_ref) and np.allclose(z.global_upper,z.old_upper);assert (z.refined_upper>=z.score-1e-5).all() and (z.refined_upper<=z.global_upper+1e-5).all();z['upper']=np.minimum(z.coarse_upper,z.refined_upper)
assert (z.upper>=z.score-1e-5).all();z['gap']=100*(z.upper-z.score).clip(lower=0)/z.upper.clip(lower=1e-12);z['coarse_gap']=100*(z.coarse_upper-z.score).clip(lower=0)/z.coarse_upper.clip(lower=1e-12);z['closed']=(z.upper-z.score).abs()<1e-6;z['strict']=z.upper<z.tight_global_upper-1e-6;z['pool_gap']=100*(z.pool_upper-z.score).clip(lower=0)/z.pool_upper.clip(lower=1e-12);z.to_csv(out/'certificates_final.csv',index=False);z.groupby(['start','scenario','mode']).agg(n=('score','size'),old_gap=('global_gap_pct','mean'),coarse_gap=('coarse_gap','mean'),new_gap=('gap','mean'),pool_gap=('pool_gap','mean'),closed=('closed','sum'),improved=('strict','sum'),mean_U=('upper','mean'),mean_L=('score','mean')).reset_index().to_csv(out/'certificate_summary.csv',index=False)
# Edition and city leave-one-out are sensitivity checks, not independent samples or confidence intervals.
w=x[(x.policy=='a111')&(x['mode']=='calibrated')&(x.start=='recorded')].copy();w['edition']=w.city+' '+w.year.astype(str);w['delta_shortcut']=w.saving-w[k].merge(x[x.policy=='shortcut'][k+['saving']],on=k,validate='one_to_one').saving.to_numpy();e=w.groupby(['edition','scenario']).agg(n=('saving','size'),saving=('saving','mean'),allin=('allin_saving','mean'),delta_shortcut=('delta_shortcut','mean')).reset_index();e.to_csv(out/'edition_summary.csv',index=False)
loo=[]
for kind in ['edition','city']:
 for name in sorted(w[kind].unique()):
  for tag,g in w[w[kind]!=name].groupby('scenario'):
   loo.append(dict(level=kind,omitted=name,scenario=tag,n=len(g),saving=g.saving.mean(),delta_shortcut=g.delta_shortcut.mean()))
pd.DataFrame(loo).to_csv(out/'leave_one_out.csv',index=False)
result={'rows':len(x),'full_space_cases':len(z),'manifest_files':files,'refined_manifest_files':ref_files,'false_approvals':int(x.error.sum()),'global_closed':int(z.closed.sum()),'strictly_improved':int(z.strict.sum()),'old_expanded_reconciled':len(c),'nested_planning_checks':'all passed','action_and_sample_accounting':'all passed','recorded_editions':int(w.edition.nunique()),'recorded_cities':int(w.city.nunique())};(out/'audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
