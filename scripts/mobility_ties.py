"""Exact tie envelopes. No random or outcome-guided choice is needed for the score rule."""
from archive_cohorts import CACHE,E,np,pd
from transfer_limits import chosen
import math,itertools


def counts(L,U,a,k):
    # Minimum directed count distance: fill mandatory then stay at anchor wherever possible.
    minimum=max(np.maximum(L-a,0).sum(),np.maximum(a-U,0).sum())
    dp=np.full(k+1,-np.inf)
    dp[0]=0
    for l,h,m in zip(L,U,a):
        z=np.full_like(dp,-np.inf)
        for t in range(int(l),int(min(h,k))+1):
            z[t:]=np.maximum(z[t:],dp[:k+1-t]+max(0,t-m))
        dp=z
    return int(minimum),int(dp[k])


def run():
    data=pd.read_csv(CACHE/'predictions.csv')
    rows=[]
    for (mode,j),t in data.groupby(['design','fold']):
        k=math.ceil(len(t)*.2)
        y=t.y.to_numpy()
        f=t.forest.to_numpy()
        a=t.additive.to_numpy()
        g=pd.factorize(t.programTitle)[0]
        def N(mask):
            return np.bincount(g[mask],minlength=g.max()+1)
        def band(z):
            v=np.sort(z)[-k]
            top=z>v
            tie=z==v
            m=k-top.sum()
            zt=np.sort(y[tie])
            return top,tie,int(m),(y[top].sum()+zt[:m].sum())/k,(y[top].sum()+zt[-m:].sum())/k
        ta,ea,na,la,ua=band(a)
        tf,ef,nf,lf,uf=band(f)
        lower=N(tf)
        upper=N(tf|ef)
        anchors=[]
        for subset in itertools.combinations(np.flatnonzero(ea),na):
            mask=ta.copy()
            mask[list(subset)]=True
            anchors.append(N(mask))
        limits=[counts(lower,upper,anchor,k) for anchor in anchors]
        dmin,dmax=min(l[0] for l in limits),max(l[1] for l in limits)
        rows.append(dict(design=mode,year=j,k=k,forest_tie=ef.sum(),taken=nf,
            sum_tie=ea.sum(),sum_taken=na,min_gap=lf-ua,max_gap=uf-la,
            all_reference_perfect=int(lf>=1-1.e-10),min_distance=dmin,max_distance=dmax))
    pd.DataFrame(rows).to_csv(E/'envelopes.csv',index=False,float_format='%.10g')


if __name__=='__main__':
    run()
