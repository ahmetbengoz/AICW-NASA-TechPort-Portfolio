"""Size-only control: relabel the partition without changing selected projects or y."""
from mobility_audit import originals,E,CACHE,chosen,np,pd,math,SEED


def optimum(y, g, a, r):
    # For frozen integer counts: best list with no transfers vs reference total.
    m=int(g.max())+1
    counts=np.bincount(g[a],minlength=m)
    order=np.lexsort((-y,g))
    start=np.cumsum(np.r_[0,np.bincount(g,minlength=m)[:-1]])
    ix=order[np.arange(len(y))-start[g[order]] < counts[g[order]]]
    assert len(ix)==sum(a)
    return (y[ix].sum()-y[r].sum())/len(ix)


def run():
    rng=np.random.default_rng(SEED+971)
    v=pd.read_csv(CACHE/'predictions.csv')
    data=[t for t in originals() if t[0]=='random']
    data.extend((i,j,t) for (i,j),t in v.groupby(['design','fold']))
    rows=[]
    for mode,j,t in data:
        ids=t.projectId.to_numpy()
        k=math.ceil(len(t)*.2)
        y=t.y.to_numpy()
        g=pd.factorize(t.programTitle)[0]
        a=chosen(t.additive.to_numpy(),k,ids)
        r=chosen(t.forest.to_numpy(),k,ids)
        actual=optimum(y,g,a,r)
        null=np.array([optimum(y,rng.permutation(g),a,r) for _ in range(999)])
        rows.append(dict(design=mode,fold=j,actual=actual,
                         changed_mean=null.mean(),prob_fixed_short=(null < -1e-10).mean(),
                         fraction_at_or_below=(null<=actual+1e-10).mean()))
    x=pd.DataFrame(rows)
    check=x.merge(pd.read_csv(E/'cohorts.csv').query('q==20'),on=['design','fold'])
    np.testing.assert_allclose(check.actual,check.zero_fixed,atol=1.e-9)
    x.to_csv(E/'partition_check.csv',index=False,float_format='%.10g')
    print(x.groupby('design').mean())


if __name__=='__main__':
    run()
