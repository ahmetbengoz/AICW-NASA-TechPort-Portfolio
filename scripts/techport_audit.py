"""Audit fixed-score transfer recommendations under alternative stresses and references."""
from ballot_audit import BASE, CACHE, OUT, ranked_path, means, np, pd, math
from transfer_limits import chosen, distance, robust, first


def worst(x,r,y,lo,hi,gamma):
    idx = np.where(r,hi-y,y-lo)*(x^r)
    return ((x@y-r@y)-np.sort(idx)[::-1][:gamma].sum())/r.sum()


def common(x,r,y,lo,hi,g):
    # All records of one programme move coherently up or down; clipping is record-specific.
    delta = (x.astype(float)-r)
    dif = np.r_[0,np.bincount(g,weights=(hi-y)*delta),np.bincount(g,weights=(lo-y)*delta)]
    return (delta@y+dif.min())/r.sum()


def run():
    OUT.mkdir(exist_ok=True,parents=True)
    data = pd.read_csv(CACHE/'predictions.csv')
    raw = pd.read_csv(CACHE/'archive.csv').set_index('projectId')
    earlier = pd.read_csv(BASE/'analysis/mobility/cohorts.csv').query('q==20')
    rows, risks, profile, compare = [], [], [], []
    for (mode,year),t in data.groupby(['design','fold']):
        k = math.ceil(.2*len(t))
        ids = t.projectId.to_numpy()
        levels = raw.loc[ids]
        y = t.y.to_numpy()
        p = 1/t.planned_trl_gain.to_numpy()
        g = pd.factorize(t.programTitle)[0]
        a = chosen(t.additive.to_numpy(),k,ids)
        q = np.bincount(g[a],minlength=g.max()+1)
        G = t.planned_trl_gain.to_numpy()
        increment = levels['end'].to_numpy()<9
        decrease = (G>1)&(levels.current.to_numpy()<levels['end'].to_numpy())
        scenarios = [('recorded',0,y,y),
                     ('one',1,np.maximum(0,y-p),np.minimum(1,y+p)),
                     ('two_levels',1,np.maximum(0,y-2*p),np.minimum(1,y+2*p)),
                     ('scaled',math.ceil(k/20),np.maximum(0,y-p),np.minimum(1,y+p)),
                     ('end_scaled',math.ceil(k/20),y*G/(G+increment),y*G/(G-decrease))]
        for name in ['forest','projection','minimal','history','ridge','equal']:
            vals = t[name].to_numpy()
            r = chosen(vals,k,ids)
            x,add,drop = ranked_path(vals,g,q,ids)
            d = len(add)
            assert d==distance(r,a,g)
            def plan(b):
                z=x.copy()
                z[add[:b]],z[drop[:b]]=True,False
                return z
            assert np.array_equal(plan(k),r)
            meta=dict(design=mode,year=year,k=k,ref=name,D=d,n=len(t),
                      anchor=a@y/k,target=r@y/k,nominal=(r@y-a@y)/k,
                      perfect=int(np.isclose(r@y,k)),ceiling=int((y==1).sum()),
                      tie=int((vals==np.sort(vals)[-k]).sum()))
            if name=='forest':
                prev=earlier[(earlier.design==mode)&(earlier.fold==year)].iloc[0]
                np.testing.assert_allclose([meta['anchor'],meta['target'],d],[prev.A,prev.R,prev.distance],atol=1.e-8)
            for label,gamma,lo,hi in scenarios:
                if label!='one' and name!='forest':
                    continue
                lo,hi=np.minimum(y,lo),np.maximum(y,hi)
                values,_=robust(y,lo,hi,g,a,r,ids,gamma)
                gaps = values/k
                need = first(values+.02*k)
                exact = first(values)
                if name=='forest' and label=='one':
                    assert int(prev.one_slack)==need and int(prev.one)==exact
                rule = np.array([worst(plan(j),r,y,lo,hi,gamma) for j in range(d+1)])
                assert np.all(rule <= gaps[:d+1]+1.e-9) and abs(rule[d])<1.e-9
                guard = worst(r,a,y,lo,hi,gamma)
                info=dict(**meta,scenario=label,guard=guard,material=int(guard>.02+1e-10),
                          need=need,exact=exact,policy=first(rule+.02),loss0=-rule[0],
                          initial=worst(a,r,y,lo,hi,gamma))
                compare.append(info)
                if name=='forest':
                    for b in range(d+1):
                        profile.append(dict(design=mode,year=year,scenario=label,b=b,
                                            best=gaps[b],score=rule[b]))
                for cap in (0,5,10,25):
                    b=math.ceil(k*cap/100)
                    gap=rule[min(b,d)]
                    stats=dict(cap=cap,b=b,rule_gap=gap,oracle=gaps[b],
                               blocked=int(b<need),miss=int(b>=need and gap<-.02-1.e-10),
                               meets=int(gap>=-.02-1.e-10))
                    assert stats['blocked']+stats['miss']+stats['meets']==1
                    if label=='one' and name=='forest':
                        rows.append(dict(**info,**stats))
                        group_gap=common(plan(b),r,y,lo,hi,g)
                        risks.append(dict(design=mode,year=year,scenario='one_programme',
                            cap=cap,gap=group_gap,hit=int(group_gap>=-.02-1.e-10)))
                    if name=='forest':
                        risks.append(dict(design=mode,year=year,scenario=label,cap=cap,
                                          gap=gap,hit=stats['meets']))
    for nm,rec in [('nasa_caps',rows),('nasa_references',compare),('nasa_stress',risks)]:
        pd.DataFrame(rec).to_csv(OUT/(nm+'.csv'),index=False,float_format='%.10g')
    pd.DataFrame(profile).to_csv(CACHE/'audit_profiles.csv',index=False)
    subset = pd.DataFrame(profile).query('year==2016 and design=="archive"')
    subset.to_csv(OUT/'nasa_example.csv',index=False,float_format='%.10g')


if __name__=='__main__':
    run()
