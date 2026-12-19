"""Evaluate a score-only transfer rule without choosing budgets from realised outcomes."""
from mobility_audit import originals,E,CACHE,chosen,np,pd,math,distance,path


def run():
    data=pd.read_csv(CACHE/'predictions.csv')
    rows=[]
    draws=[]
    rng=np.random.default_rng(41384)
    for mode,j,t in [*originals(), *((tag,j,a) for (tag,j),a in data.groupby(['design','fold']))]:
        ids=t.projectId.to_numpy()
        k=math.ceil(.2*len(t))
        g=t.programTitle.to_numpy()
        a=chosen(t.additive.to_numpy(),k,ids)
        v=t.forest.to_numpy()
        r=chosen(v,k,ids)
        order=np.lexsort((ids,-v))
        z=np.empty(len(t))
        z[order]=np.arange(len(t),0,-1)
        plan=path(z,g,a,ids)
        for pct in (0,5,10,25,100):
            b=math.ceil(k*pct/100)
            x=plan[b]
            y=t.y.to_numpy()
            step=1/t.planned_trl_gain.to_numpy()
            worst=np.where(r,np.minimum(1-y,step),np.minimum(y,step))
            loss=np.max(worst*(x^r))
            gap=(x@y-r@y)/k
            rows.append(dict(design=mode,fold=j,pct=pct,permitted=b,used=distance(x,a,g),
                             gap=gap,protected=gap-loss/k))
        if mode not in ('archive','noSB'):
            continue
        for draw in range(250):
            priority=rng.permutation(len(ids))
            a=chosen(t.additive.to_numpy(),k,priority)
            r=chosen(v,k,priority)
            order=np.lexsort((priority,-v))
            z[order]=np.arange(len(t),0,-1)
            plan=path(z,g,a,priority)
            for pct in (0,5,10,25):
                x=plan[math.ceil(k*pct/100)]
                worst=np.where(r,np.minimum(1-y,step),np.minimum(y,step))
                gap=(x@y-r@y-np.max(worst*(x^r)))/k
                draws.append(dict(design=mode,fold=j,draw=draw,pct=pct,hit=int(gap>=-.02-1.e-10)))
    pd.DataFrame(draws).groupby(['design','draw','pct']).hit.sum().groupby(
        level=[0,2]).quantile([.05,.50,.95],interpolation='nearest').rename_axis(
        ['design','pct','quantile']).to_csv(E/'policy_ties.csv')
    res=pd.DataFrame(rows)
    assert res[res.pct==100].protected.abs().max()<1.e-10
    res.to_csv(E/'score_policy.csv',index=False,float_format='%.10g')


if __name__=='__main__':
    run()
