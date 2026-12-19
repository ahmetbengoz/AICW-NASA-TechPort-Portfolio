"""An independent mixed-integer formulation at and below the reported thresholds."""
from mobility_audit import originals,E,CACHE,chosen,np,pd,math
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import hstack,vstack,eye,csr_matrix


def check(t,b,gamma):
    # Decision: binary membership, programme excesses, budget dual scalar and slacks.
    n=len(t)
    k=math.ceil(n*.2)
    ids=t.projectId.to_numpy()
    a=chosen(t.additive.to_numpy(),k,ids)
    r=chosen(t.forest.to_numpy(),k,ids)
    y=t.y.to_numpy()
    p=1/t.planned_trl_gain.to_numpy()
    delta=np.minimum(p,np.where(r,1.-y,y))
    G=csr_matrix(pd.get_dummies(t.programTitle,dtype=float).to_numpy().T)
    m=G.shape[0]
    c=np.r_[-y,np.zeros(m),gamma,np.ones(n)]
    A=vstack([hstack([np.ones((1,n)),csr_matrix((1,m+1+n))]),
              hstack([G,-eye(m),csr_matrix((m,1+n))]),
              hstack([csr_matrix((1,n)),np.ones((1,m)),csr_matrix((1,1+n))]),
              hstack([eye(n).multiply(delta*(1.-2.*r)),csr_matrix((n,m)),-np.ones((n,1)),-eye(n)])]).tocsr()
    lower=np.r_[k,np.full(m+1+n,-np.inf)]
    upper=np.r_[k,G@a,b,-r.astype(float)*delta]
    res=milp(c,integrality=np.r_[np.ones(n),np.zeros(m+1+n)],bounds=Bounds(
        np.zeros(len(c)),np.r_[np.ones(n),np.full(m,k),1,np.ones(n)]),
        constraints=LinearConstraint(A,lower,upper),options=dict(mip_rel_gap=0.))
    assert res.success,res.message
    return (-res.fun-y@r)/k


def run():
    data=pd.read_csv(CACHE/'predictions.csv')
    curves=pd.read_csv(CACHE/'curves.csv')
    rows=[]
    for (mode,year),t in data.groupby(['design','fold']):
        z=curves[(curves.design==mode)&(curves.fold==year)]
        for label,gamma in [('zero',0),('one',1),('fivepct',math.ceil(math.ceil(len(t)*.2)/20))]:
            c=z[z.scenario==label].set_index('budget').advantage
            hit=int(c[c>=-1.e-10].index[0])
            for b in sorted({max(0,hit-1),hit}):
                val=check(t,b,gamma)
                assert abs(c.loc[b]-val)<1.e-7,(mode,year,b,c.loc[b],val)
                rows.append(dict(design=mode,year=year,gamma=gamma,b=b,
                                 optimizer=val,profile=c.loc[b],error=abs(val-c.loc[b])))
        print(mode,year,len(rows),flush=True)
    pd.DataFrame(rows).to_csv(E/'milp.csv',index=False,float_format='%.10g')


if __name__=='__main__':
    run()
