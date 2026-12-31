"""Reprice and reselect frozen pilot-generated plans. Not a new raw-data sample-size search."""
import sys,pathlib,numpy as np,pandas as pd
here=pathlib.Path(__file__).parent;base=pathlib.Path(sys.argv[1]) if len(sys.argv)>1 else here.parent/'ord_ci_verified'
a=pd.read_csv(base/'archive.csv'); main=a[a.design==0].copy();assert len(main)==21000 and (main.price==1).all()
keys=['city','year','draw','start']; meta=[]; outputs=[]
cert=pd.read_csv(base/'certificates.csv');tight=pd.read_csv(base/'tight.csv').assign(start='recorded'); cert=pd.concat([cert[cert.start=='constructed'],tight],ignore_index=True)
UB=cert.set_index(keys+['policy']).upper
modes={'fixed':['open_fixed','menu_fixed','margin','shortcut','active','proportional','fee','local','transfer','copy'],'scenario':['open_scenario','menu_scenario'],'calibrated':['open_calibrated','menu_calibrated']}
for (city,year),allg in a.groupby(['city','year']):
    fullm=np.array([list(map(int,s.split(':'))) for s in allg.m]);n=fullm.max(0);N=int(allg.N.iloc[0]);H=len(n);good=n.sum()==N;assert (allg.N==N).all();meta.append(dict(city=city,year=year,groups=H,N=N,sum_max=int(n.sum()),identified=good))
    g=main[(main.city==city)&(main.year==year)].copy();g['A']=g.ct*g.t+g.cf*g.r;g['D']=N-g.A-g.M
    comp=g[g.policy=='complete'].set_index(keys);assert len(comp) in [100,200]
    scenarios={f'{tag}_q{q:g}':(np.full(H,q),np.full(H,price),np.zeros(H)) for tag,price in [('base',1),('folder_med',48/31),('box_med',61/31),('folder_mean',57/35),('box_mean',67/35),('folder_total_med',73/56),('box_total_med',86/56),('folder_total_mean',82/60),('box_total_mean',92/60)] for q in [.1,.25,.5,1.]}
    if good:
        order=np.argsort(np.argsort(n,kind='stable'),kind='stable')%3
        for q in [.25,.5,1.]:
            for tag,prices in [('mixed_access',[1,48/31,61/31]),('mixed_total',[1,73/56,86/56])]:scenarios[f'{tag}_q{q:g}']=(q*np.array([.5,.75,1.])[order],np.array(prices)[order],np.array([0,5,10])[order])
    for mode,names in modes.items():
        t=g[g.policy.isin(names)].copy(); t=t.set_index(keys); t['ord']=t.policy.map({v:i for i,v in enumerate(names)});t=t.reset_index().sort_values(keys+['ord']).reset_index(drop=True)
        mm=np.array([list(map(int,s.split(':'))) for s in t.m]);assert (mm.sum(1)==t.M).all()
        valid=t.attempt & (t.score>0)&(t.D>0);p=np.where(valid,1 if mode=='fixed' else np.clip(t.score/t.D.replace(0,np.nan),0,1),0);p=np.nan_to_num(p)
        C=t[keys].merge(comp[['regret','feasible']].reset_index(),on=keys,how='left'); upper=UB.xs('open_'+mode,level='policy').reindex(pd.MultiIndex.from_frame(t[keys])).to_numpy()
        for tag,(q,price,f) in scenarios.items():
            Q0=float(q@n if good else q[0]*N);Q=Q0-mm@q;P=mm@(price-1)+(mm>0)@f
            S=np.where(valid&(Q>t.A),np.maximum(0,p*(Q-t.A)-P),0);sav=np.where(t.early,Q-t.A+t.F-N,0)-P
            u=np.minimum(Q0,q.max()*upper);assert (S<=u+1e-5).all(),(city,year,mode,tag,float(np.max(S-u)))
            b=t[keys+['policy','early','false','delivered','regret','F','M']].copy();b['score']=S;b['upper']=u;b['saving']=100*sav/t.F;b['completion_regret']=C.regret;b['completion_feasible']=C.feasible
            inds=b.groupby(keys,sort=False).score.idxmax()
            for pol,x in [('reselected',b.loc[inds].copy()),('expanded_gated',b[b.policy=='open_'+mode].copy())]:
                use=x.score>1e-8;x['selected']=np.where(use,x.policy,'completion');x['attempt']=use;x['early']=use&x.early;x['error']=use&x['false'];x['unmet']=np.where(use,~x.delivered,~x.completion_feasible);x['saving']=np.where(use,x.saving,0.);x['loss']=x.saving< -1e-8;x['regret']=100*np.where(use,x.regret,x.completion_regret);x['M']=np.where(use,x.M,0);x['policy']=pol;x['mode']=mode;x['scenario']=tag;outputs.append(x[keys+['mode','scenario','policy','selected','score','upper','attempt','early','error','unmet','saving','loss','regret','M']])
pd.DataFrame(meta).to_csv(here/'district_identification.csv',index=False)
b=pd.concat(outputs,ignore_index=True);b.to_csv(here/'archive_reselected.csv.gz',index=False,compression={'method':'gzip','mtime':0});s=b.groupby(['start','mode','scenario','policy']).agg(n=('score','size'),mean=('saving','mean'),worst=('saving','min'),losses=('loss','sum'),attempt=('attempt','sum'),early=('early','sum'),error=('error','sum'),unmet=('unmet','sum'),regret=('regret','mean'),score=('score','mean'),upper=('upper','mean')).reset_index();s.to_csv(here/'archive_reselected_summary.csv',index=False)
print('rows',len(b),'cases',len(main)//15,'identified archives',sum(m['identified'] for m in meta));print(s[(s.start=='recorded')&(s['mode']=='calibrated')&(s.policy=='reselected') & s.scenario.isin(['base_q0.25','box_med_q0.25','box_total_med_q0.25','mixed_access_q0.25','mixed_total_q0.25','mixed_access_q0.5','mixed_total_q0.5','base_q1'])].to_string(index=False))
