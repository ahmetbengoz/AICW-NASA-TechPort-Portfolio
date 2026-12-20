"""Implementable alternatives to hindsight repair, and a one-history control."""
from pathlib import Path
import sys
import math
from panel_audit import (np,pd,split,SEED,CITIES,read_block,freeze,hamilton,ranked_path,
                         LIMIT,OUT,EPS,CACHE,publish)


def at_cap(scores,ids,g,q,b):
    a,add,drop=ranked_path(scores,g,q,ids)
    a[add[:b]],a[drop[:b]]=True,False
    return a


def run(folder,other=None):
    draws=pd.read_csv(CACHE/'panel_draws.csv').query('pilot==10 & capacity==20 & floor==0 & tol==.01')
    records=[]
    for city,years in CITIES.items():
        location=Path(folder if city=='warszawa' or not other else other)
        for year in years:
            files=sorted(location.glob(f'poland_{city}_{year}_?*.pb'))
            local,blocks=zip(*(read_block(f,city) for f in files))
            ids=np.concatenate(local)
            sizes=np.array(list(map(len,local)))
            g=np.repeat(np.arange(len(files)),sizes)
            k=math.ceil(len(g)*.2)
            q=hamilton(sizes,k,sizes)
            b=math.ceil(k*.1)
            outcomes=np.concatenate([a.sum(axis=0).A1/a.shape[0] for a in blocks])
            for row in draws.query('city==@city & edition==@year').itertuples():
                pilot,validation,_,n,m,samples=split(blocks,[SEED,year,row.draw],10,30)
                a,add,drop,lp,lv,_=freeze(ids,g,q,pilot,validation,n,m,samples,LIMIT[city],None)
                ref=at_cap(pilot,ids,g,q,k)
                x=at_cap(pilot,ids,g,q,b)
                counts=np.bincount(g[x],minlength=len(q))
                ns=np.array([p.shape[0] for p,v in samples])
                est=(ns[g]*pilot+n[g]*validation)/(ns[g]+n[g])
                within=at_cap(est,ids,g,counts,0)
                update=at_cap(est,ids,g,q,b)
                assert np.array_equal(np.bincount(g[within],minlength=len(q)),counts)
                def loss(z):
                    return outcomes[ref].mean()-outcomes[z].mean()
                def passes(z):
                    return int(loss(z)<=.01+EPS)
                assert abs(loss(x)-row.shortfall)<1e-10
                bad=(row.H<=b<row.P)
                info=dict(city=city,edition=year,draw=row.draw,
                    original=passes(x),within=passes(within),update=passes(update),
                    lost_within=passes(x)*(1-passes(within)),lost_update=passes(x)*(1-passes(update)),
                    changed_within=int((within & ~x).sum()),changed_update=int((update & ~x).sum()),
                    missed=int(bad),within_rescue=int(bad)*passes(within),update_rescue=int(bad)*passes(update),
                    original_loss=loss(x),within_loss=loss(within),update_loss=loss(update))
                older=draws.query('city==@city & edition<@year & draw==@row.draw')
                if len(older):
                    margin=max(0,((older.suffix-older.naive)/older.k).max())
                    j=min(row.D,row.naive+math.ceil(margin*k-1e-11))
                    info.update(matched_buffer=j,matched_fail=1-passes(at_cap(pilot,ids,g,q,j)))
                records.append(info)
    r=pd.DataFrame(records)
    publish(r.groupby(['city','edition']).mean(numeric_only=True).drop(columns='draw').reset_index(),'controls')
    detail=r.query('missed==1').merge(pd.read_csv(OUT/'repair_draws.csv')[['city','edition','draw','repair']],
                                      on=['city','edition','draw'],validate='one_to_one')
    assert len(detail)==r.missed.sum()
    publish(detail.groupby('repair')[['missed','within_rescue','update_rescue']].sum().reset_index(),'rescues')


if __name__=='__main__':
    run(*sys.argv[1:])
