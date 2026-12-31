"""Verify downloaded CI bytes and recompute key results from the raw ledgers."""
import sys,json,hashlib, pathlib
import numpy as np,pandas as pd
p=pathlib.Path(sys.argv[1]);out=pathlib.Path(__file__).parent
m=json.loads((p/'RUN_MANIFEST.json').read_text()); checks={k:hashlib.sha256((p/k).read_bytes()).hexdigest()==v for k,v in m['files'].items()};assert all(checks.values())
a=pd.read_csv(p/'archive.csv');assert len(a)==22890 and np.allclose(a.cost,a.action+a.reads+a.premium) and np.allclose(a.total,a.cost+a.pilot);assert ((a.F<=a.FM+1e-8)|~a.menu_pass).all();assert not (a.false & ~a.early).any();assert (a.M==a.m.map(lambda s:sum(map(int,s.split(':'))))).all()
x=a.query('design==0').copy();x['saving']=100*(1-x.cost/x.F);x['allin']=100*(1-x.total/(x.pilot+x.F));x['rr']=100*x.regret
assert len(x)==21000 and not x.duplicated(['city','year','draw','start','policy']).any();main=x.groupby(['start','policy']).agg(n=('F','size'),mean=('saving','mean'),allin=('allin','mean'),early=('early','sum'),errors=('false','sum'),regret=('rr','mean')).reset_index();old=pd.read_csv(p/'main.csv');t=main.merge(old,on=['start','policy']);assert len(t)==30
for k in ['mean','allin','early','errors','regret','n']:assert np.allclose(t[k+'_x'],t[k+'_y'],equal_nan=True)
c=pd.read_csv(p/'certificates.csv');t=pd.read_csv(p/'tight.csv');assert len(c)==4200 and len(t)==1800 and (c.upper+1e-7>=c.lower).all() and (t.upper+1e-7>=t.lower).all();g=pd.concat([c.query('start=="constructed"'),t.assign(start='recorded')]);assert len(g)==4200;closed=int((g.gap<=1e-7).sum());assert closed==1176
r=pd.read_csv(p/'repriced.csv');assert len(r)==7200 and not r.duplicated(['city','year','draw','q','policy']).any();rs=r.groupby(['policy','q']).agg(attempted=('attempted','sum'),early=('early','sum'),error=('error','sum'),saving=('saving','mean')).reset_index();s=pd.read_csv(p/'reprice_summary.csv');rs=rs.merge(s,on=['policy','q']);assert len(rs)==12
for k in ['attempted','early','error','saving']:assert np.allclose(rs[k+'_x'],rs[k+'_y'])
# Measured retrieval times are from Rhode Island; 61/31 is a retrieval-only
# new-box/same-box proxy, not a measured random/sequential total cost ratio.
# 86/56 mixes a median retrieval with mean interpretation; scenario only.
rows=[]
for st,pol in [('recorded','open_calibrated'),('recorded','open_fixed'),('recorded','shortcut'),('constructed','open_fixed')]:
 z=x[(x.start==st)&(x.policy==pol)];assert (z.price==1).all()
 for price_name,price in [('unit',1.),('retrieval_plus_coding_proxy',86/56),('retrieval_only_proxy',61/31)]:
  # Astar=F-N; success action is z.action; failure retains full cost.
  for q in [0,.1,.25,.5,1.]:
   gain=np.where(z.early,q*(z.N-z.M)-z.action+(z.F-z.N),0.)-(price-1)*z.M
   sv=100*gain/z.F;rows.append(dict(start=st,policy=pol,price_label=price_name,price=price,q=q,replays=len(z),mean_saving=sv.mean(),worst_saving=sv.min(),losses=int((sv<-1e-9).sum())))
res=pd.DataFrame(rows);res.to_csv(out/'operational_proxy_sensitivity.csv',index=False)
main.to_csv(out/'verified_main.csv',index=False)
summary={'revision':m['analysis_revision'],'sha256_checks':len(checks),'all_hashes_match':all(checks.values()),'archive_rows':len(a),'main_rows':len(x),'summary_comparisons':len(old),'certificates':len(c),'closed_certificates':closed,'repricing_rows':len(r),'repricing_summary_checks':len(rs),'boulder_audit_cards':135,'boulder_manifest_cards':396121,'boulder_audit_share_percent':100*135/396121}
(out/'ci_verification.json').write_text(json.dumps(summary,indent=2));print(summary);print(res.query('start=="recorded" and policy=="open_calibrated"').to_string(index=False))
