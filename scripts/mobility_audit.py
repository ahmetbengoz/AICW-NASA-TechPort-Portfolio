"""Audit policy/count crossovers, attainable scores and shared corrections."""
from audit_shortlists import (np,pd,math,samples,plans,OUT,quota,allocate,components,SEED,
                              rarity_transform,training_normalize,RandomForestRegressor,
                              RF_KWARGS,make_pipeline,StandardScaler,Ridge)
from archive_cohorts import E, CACHE
from transfer_limits import chosen, distance, path, first, robust


def originals():
    d = samples()[2]
    predictions = pd.read_csv(OUT/'allocations.csv')
    predictions = predictions.loc[predictions.outcome=='attainment']
    for design,j,tr,te in plans(d):
        tb=d.iloc[te].copy()
        frame=predictions[(predictions.design==design)&(predictions.fold==j)]
        z=frame.pivot(index='project_id',columns='rule',values='score').loc[tb.projectId]
        for col in ['forest','additive','ridge','minimal','equal','range_signed','range_fixed']:
            tb[col]=z[col].to_numpy()
        tb['history']=z.programme_mean.to_numpy()
        x=rarity_transform(d.iloc[tr],d.iloc[tr])
        xte=rarity_transform(d.iloc[tr],tb)
        seed=SEED+20000+(j-1 if design=='random' else (24+j if design=='grouped' else j))
        teacher=RandomForestRegressor(**RF_KWARGS,random_state=seed).fit(x,d.iloc[tr].trl_goal_attainment)
        np.testing.assert_allclose(teacher.predict(xte),tb.forest,atol=1e-10)
        tb['projection']=make_pipeline(StandardScaler(),Ridge(alpha=1.)).fit(
            training_normalize(x,x),teacher.predict(x)).predict(training_normalize(x,xte))
        yield design,j,tb.assign(ntrain=len(tr),y=tb.trl_goal_attainment)


def evaluate(design,fold,t,q,rows,scores,curves):
    n=len(t)
    k=math.ceil(n*q/100)
    groups=t.programTitle.to_numpy()
    ids=t.projectId.to_numpy()
    y=t.y.to_numpy()
    p=1/t.planned_trl_gain.to_numpy()
    va=t.additive.to_numpy()
    vr=t.forest.to_numpy()
    a=chosen(va,k,ids)
    r=chosen(vr,k,ids)
    d=distance(a,r,groups)
    meta=dict(design=design,fold=fold,q=q,n=n,k=k)
    # Pooled scores and proportional weights use expected tie breaking.
    for rule in ('additive','forest','history','equal','ridge','minimal','projection','range_fixed','range_signed'):
        if rule not in t:
            continue
        v=t[rule].to_numpy()
        mass=allocate(v,k)
        lift,mix,within=components(y,groups,mass)
        prop=quota(v,groups,k)@y/k-y.mean()
        scores.append(dict(**meta,rule=rule,lift=lift,mix=mix,within=within,proportional=prop,
                           boundary=int(((mass>0)&(mass<1)).any())))
    # Integer lists: test IDs ascending for tied scores. Primary random lists are untied.
    aa=a@y/k
    rr=r@y/k
    order=np.lexsort((ids,-vr))
    priority=np.empty(n)
    priority[order]=np.arange(n,0,-1)
    ra=path(priority,groups,a,ids)@y/k
    assert np.isclose(ra[d],rr)
    ar=path(va,groups,r,ids)[0]@y/k
    # The integer path resolves predictive ties by the same strict priority throughout.
    row=dict(**meta,train=int(t.ntrain.iloc[0]),programmes=t.programTitle.nunique(),
             varying=int((t.groupby('programTitle').y.nunique()>1).sum()),
             pool=y.mean(),A=aa,R=rr,gap=rr-aa,forest_at_A=ra[0],sum_at_R=ar,
             mix_shapley=(ar-aa+rr-ra[0])/2,rank_shapley=(ra[0]-aa+rr-ar)/2,
             distance=d,different=int((r & ~a).sum()))
    assert np.isclose(row['mix_shapley']+row['rank_shapley'],rr-aa)
    for name,gamma in [('zero',0),('one',1),('two',2),('fivepct',math.ceil(k/20)),('box',2*k)]:
        vals,lists=robust(y,np.maximum(0,y-p),np.minimum(1,y+p),groups,a,r,ids,gamma)
        need=first(vals)
        assert need<=d and (np.diff(vals)>=-1e-8).all()
        row[name]=need
        row[name+'_slack']=first(vals+.02*k)
        row[name+'_nonconcave']=int((np.diff(vals,2)>1e-8).any())
        row[name+'_fixed']=vals[0]/k
        if name=='zero':
            assert np.allclose(vals,(path(y,groups,a,ids)@y-r@y))
            row['at_need']=ra[need]-rr
            row['forest_need']=next((i for i,v in enumerate(ra) if v>=rr-1.e-10),-1)
            row['path_dips']=int((np.diff(ra)<-1.e-10).any())
        if q==20:
            for b in range(k+1):
                curves.append(dict(**meta,scenario=name,budget=b,
                                   advantage=vals[b]/k,score_path=ra[b]-rr))
    assert row['zero']<=row['one']<=row['two']<=row['box']
    assert row['zero']<=row['fivepct']<=row['box']
    rows.append(row)


def run():
    rows,scores,curves=[],[],[]
    E.mkdir(parents=True,exist_ok=True)
    for design,j,t in originals():
        for q in (10,20,30):
            evaluate(design,j,t,q,rows,scores,curves)
    v=pd.read_csv(CACHE/'predictions.csv')
    for (design,j),t in v.groupby(['design','fold']):
        for q in (10,20,30):
            evaluate(design,j,t,q,rows,scores,curves)
    info=pd.DataFrame(rows)
    pol=pd.DataFrame(scores)
    info.to_csv(E/'cohorts.csv',index=False,float_format='%.10g')
    pol.to_csv(CACHE/'scores.csv',index=False,float_format='%.10g')
    pol.groupby(['design','q','rule'])[['lift','mix','within','proportional','boundary']].mean().to_csv(
        E/'policies.csv',float_format='%.10g')
    pd.DataFrame(curves).to_csv(CACHE/'curves.csv',index=False,float_format='%.10g')
    print(info[info.q==20].groupby('design')[['gap','mix_shapley','rank_shapley','zero','one']].mean())


if __name__=='__main__':
    run()
