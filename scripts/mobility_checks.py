"""Bounds against exact optimization, tie lotteries and homogeneity diagnostics."""
from mobility_audit import originals, E, CACHE, chosen, path, distance, robust, first, pd, np, math, SEED
from transfer_limits import deficit_floor
from audit_shortlists import components, allocate, quota, samples, plans, policies


def thresholds(v, f, groups, k, ids, y, lo, hi, gamma):
    a=chosen(v,k,ids)
    r=chosen(f,k,ids)
    vals,_=robust(y,lo,hi,groups,a,r,ids,gamma)
    deficit=deficit_floor(y,lo,groups,a,r,gamma)
    dr=k-r@y
    assert (vals<=dr-deficit+1e-8).all() and (vals>=-deficit-1.e-8).all()
    return dict(saturated=int(dr<1.e-9),distance=distance(a,r,groups),
                lower=first(dr-deficit), need=first(vals), upper=first(-deficit),
                slack=first(vals+.02*k),slack_lower=first(dr-deficit+.02*k),
                slack_upper=first(.02*k-deficit))


def audit(data):
    rng=np.random.default_rng(SEED+801)
    rows, draws = [], []
    for mode,j,t in data:
        g=pd.factorize(t.programTitle)[0]
        ids=t.projectId.to_numpy()
        y=t.y.to_numpy()
        h=1/t.planned_trl_gain.to_numpy()
        lo,hi=np.maximum(y-h,0),np.minimum(y+h,1)
        f=t.forest.to_numpy()
        v=t.additive.to_numpy()
        k=math.ceil(len(t)*.2)
        for gam in sorted({0,1,2,math.ceil(k/20)}):
            rows.append(dict(design=mode,fold=j,gamma=gam,
                             **thresholds(v,f,g,k,ids,y,lo,hi,gam)))
        if mode not in ('archive','noSB'):
            continue
        for draw in range(250):
            priority=rng.permutation(len(ids))
            a=chosen(v,k,priority)
            r=chosen(f,k,priority)
            basic=path(y,g,a,priority)@y-r@y
            vals,_=robust(y,lo,hi,g,a,r,priority,1)
            draws.append(dict(design=mode,fold=j,draw=draw,zero=first(basic),one=first(vals),
                              slack=first(vals+.02*k),gap=(r@y-a@y)/k,distance=distance(a,r,g)))
        print(mode,j,flush=True)
    pd.DataFrame(rows).to_csv(E/'bounds.csv',index=False)
    m=pd.DataFrame(draws)
    m.to_csv(CACHE/'lotteries.csv',index=False)
    m.groupby(['design','fold'])[['gap','distance','zero','one','slack']].quantile(
        [.05,.50,.95],interpolation='nearest').rename_axis(['design','year','quantile']).to_csv(
            E/'ties.csv',float_format='%.10g')


def heterogeneity():
    # Defined by observed outcomes, so descriptive only. Refit on seven variable programmes.
    d=samples()[2]
    d=d[d.groupby('programTitle').trl_goal_attainment.transform('nunique')>1].reset_index(drop=True)
    rows=[]
    for mode,j,tr,te in plans(d):
        if mode!='random':
            break
        train,candidates=d.iloc[tr].reset_index(drop=True),d.iloc[te].reset_index(drop=True)
        scores, *_=policies(train,candidates,'trl_goal_attainment','random',SEED+19999+j)
        g=candidates.programTitle.to_numpy()
        y=candidates.trl_goal_attainment.to_numpy()
        k=math.ceil(.2*len(y))
        for rule in ('additive','forest','programme_mean'):
            z=scores[rule]
            lift,mix,within=components(y,g,allocate(z,k))
            rows.append(dict(fold=j,rule=rule,lift=lift,mix=mix,within=within,
                             proportional=quota(z,g,k)@y/k-y.mean()))
    pd.DataFrame(rows).to_csv(E/'heterogeneity.csv',index=False,float_format='%.10g')


def run():
    v=pd.read_csv(CACHE/'predictions.csv')
    data=[*originals(), *((tag,j,a) for (tag,j),a in v.groupby(['design','fold']))]
    audit(data)
    heterogeneity()


if __name__=='__main__':
    run()
