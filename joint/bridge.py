"""Run with the same inputs as run.py. Modes 0/1: constructed/archived start, basic/refined bound."""
import csv
def selected(f):
    block=f.read_text(encoding='utf-8-sig').split('PROJECTS\n')[1].split('VOTES\n')[0]
    return [int(r['selected']) for r in csv.DictReader(block.splitlines(),delimiter=';')]
import sys,hashlib,math
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from scipy.sparse import csr_matrix
CITIES={'warszawa':(2020,2021,2022,2023),'lodz':(2020,2022),'zabrze':(2020,2021)}
LIMIT={'warszawa':15,'lodz':5,'zabrze':1}
EXPECTED='52a30bf90275b0273dcc853db86e8d7b56c367002f66ef640d347505c2ffaa1b'
EPS=1e-12


def read_block(file,city):
    rows=file.read_text(encoding="utf-8-sig").splitlines()
    i,j=rows.index('PROJECTS'),rows.index('VOTES')
    meta=dict(x.split(';',1) for x in rows[2:i])
    assert meta['vote_type']=='approval' and int(meta['max_length'])==LIMIT[city]
    pj=[x.split(';') for x in rows[i+2:j]]
    ids=[r[0] for r in pj]
    k={x:i for i,x in enumerate(ids)}
    assert len(k)==len(ids)==int(meta['num_projects'])
    raw=np.array([int(r[rows[i+1].split(';').index('votes')]) for r in pj])
    col=rows[j+1].split(';').index('vote')
    index,ptr,tot=[],[0],np.zeros(len(k),int)
    for line in rows[j+2:]:
        vote=line.split(';')[col].split(',')
        assert 1<=len(vote)<=LIMIT[city]
        for x in vote:
            tot[k[x]]+=1
        index.extend(k[x] for x in dict.fromkeys(vote))
        ptr.append(len(index))
    assert len(ptr)-1==int(meta['num_votes']) and np.array_equal(tot,raw)
    assert tot.sum()-len(index)==int(file.name=='poland_warszawa_2022_wola.pb')
    a=csr_matrix((np.ones(len(index),np.int32),index,ptr),shape=(len(ptr)-1,len(k)))
    return np.array(ids,dtype=int if city=='warszawa' else str),a

def hamilton(weights, k, sizes):
    raw = k*np.asarray(weights)/np.sum(weights)
    q = np.floor(raw).astype(int)
    q[np.argsort(q-raw, kind='stable')[:k-q.sum()]] += 1
    assert (q <= sizes).all() and q.sum() == k
    return q

def run(args):
    city,year,files,anchor=args
    data=[read_block(f,city) for f in files]
    T=np.array([a.shape[0] for _,a in data]); size=np.array([len(i) for i,_ in data])
    g=np.repeat(np.arange(len(T)),size); k=math.ceil(sum(size)/5)
    q=hamilton(size,k,size); u=T//10; n=T-2*u
    ids=np.concatenate([ix for ix,_ in data])
    F=np.concatenate([a.sum(axis=0).A1/t for (_,a),t in zip(data,T)])
    def pick(v):
        x=np.zeros(len(g),int);x[np.lexsort((ids,-v))[:k]]=1;return x
    rows=[]
    chosen=np.array([v for file in files for v in selected(file)])
    assert set(chosen)=={0,1}
    if anchor>0:
        k=chosen.sum()
        q=hamilton(size,k,size) if anchor==1 else np.bincount(g,weights=chosen).astype(int)
    assert q.sum()==k
    for draw in range(100):
        rng=np.random.default_rng([781004,year,draw,int(city=='lodz')])
        A=[a[rng.permutation(t)] for (_,a),t in zip(data,T)]
        f=np.concatenate([a[:b].sum(axis=0).A1/b for a,b in zip(A,u)])
        z=np.concatenate([a[:2*b].sum(axis=0).A1/(2*b) for a,b in zip(A,u)])
        R=pick(f); X=np.zeros(len(g),int)
        for h,b in enumerate(q):
            jj=np.flatnonzero(g==h);X[jj[np.lexsort((ids[jj],-f[jj]))[:b]]]=1
        if anchor==3:X=chosen.copy()
        assert np.array_equal(np.bincount(g,weights=X),q)
        menu={}
        def add(x):
            d=R-x; t=int(abs(np.bincount(g,weights=x)-q).sum()/2)
            s=int((x>X).sum())-t
            assert s>=0
            W=sum(np.minimum(LIMIT[city],np.bincount(g[d==l],minlength=len(T))) for l in [-1,1])
            w=n*W/(k*T)
            menu[x.tobytes()]=(t,s,d,w,d@z/k,d@F/k)
        add(X);add(R)
        # each count on pilot and revised rankings with reopening penalties
        for v in [f,z,z+.01*X,z+.04*X]:
            order=np.lexsort((ids,-v)); local=np.zeros(len(g),int)
            for h,b in enumerate(q): local[order[g[order]==h][:b]]=1
            plus=order[local[order]==0]; minus=order[local[order]==1][::-1]
            add(local)
            pos=np.argsort(order)
            for i,j in zip(plus,minus):
                if pos[i]>pos[j]:break
                local[i]=1;local[j]=0;add(local)
        L=list(menu.values());t,s,d,w,e,y=map(np.array,zip(*L))
        # common audit sizes per candidate, vectorised greedy threshold
        for tol in [.005,.01,.02]:
            sharp=1; reserve=.5
            budget=np.maximum(0,tol-e)**2*reserve**2/np.log(20)
            active=w>0; a=w*w*((1+2/n)/2 if sharp else 1)
            hi=np.max(n/np.where(active,w,np.inf),axis=1)*2;lo=np.zeros(len(L))
            def at(v):return np.minimum(n,np.floor(.5+np.sqrt(.25+(np.sqrt(a)*v[:,None])**2)).astype(int))*active
            def proxy(m):return (a*(1/m.clip(1)-1/n)).sum(1)
            for _ in range(32):
                mid=(lo+hi)/2; ok=proxy(at(mid))<=budget
                hi=np.where(ok,mid,hi);lo=np.where(ok,lo,mid)
            M=at(lo)
            while True:
                ix=np.where(proxy(M)>budget)[0]
                if not len(ix):break
                b=M[ix];j=np.argmax(np.where(b<n,a[ix]/(b.clip(1)*(b+1)),0),axis=1)
                M[ix,j]+=1
            assert np.allclose(proxy(M),np.minimum(proxy(M),budget))
            # feasibility at one fewer read: remove least valuable last read
            prev=np.min(np.where(M>1,a/(M.clip(1)*(M-1).clip(1)),np.inf),axis=1)
            assert ((proxy(M)+prev>budget-1e-15)|(M.sum(1)==0)).all()
            cached={}
            for price,ratio in [(100,1)]:
                charge=price*(t+ratio*(t+s))
                for cap in [.2]:
                    allowed=t<=math.ceil(k*cap)
                    best=int(np.argmin(np.where(allowed&(y<=tol+EPS),charge,np.inf)))
                    full=n.sum()+(charge[best] if (allowed&(y<=tol+EPS)).any() else 0)
                    if not (allowed&(y<=tol+EPS)).any():best=-1
                    def plan(name,mask,m):
                        mask=mask&allowed
                        if not np.any(mask&(e<=tol+EPS)):
                            rows.append([city,year,draw,tol,price,ratio,name,k,len(L),n.sum(),T.sum(),0,0,0,0,np.nan,np.nan,np.nan,0,0,full,full,t[best] if best>=0 else -1,s[best] if best>=0 else -1,0,int((y<=tol+EPS).sum()),0,reserve,cap])
                            return
                        score=np.where(mask&(e<=tol+EPS),m.sum(1)+charge,np.inf)
                        j=score.argmin()
                        if not np.isfinite(score[j]):return
                        b=m[j];key=(j,tuple(b))
                        if key not in cached:
                            delta=np.split(d[j],np.cumsum(size)[:-1])
                            est=0.
                            for h,(arr,x,r) in enumerate(zip(A,delta,b)):
                                if r:
                                    c=2*u[h]
                                    est+=(arr[:c].sum(axis=0).A1@x+n[h]*(arr[c:c+r].sum(axis=0).A1@x)/r)/(k*T[h])
                            cached[key]=est+math.sqrt(np.log(20)*(a[j]*(1/b.clip(1)-1/n)).sum())
                        ub=cached[key];passed=ub<=tol+EPS
                        if not d[j].any(): assert ub==0
                        if np.array_equal(b*active[j],n*active[j]): assert abs(ub-y[j])<1e-9
                        cost=score[j] if passed else full
                        rows.append([city,year,draw,tol,price,ratio,name,k,len(L),n.sum(),T.sum(),t[j],s[j],b.sum(),sum(b>0),e[j],ub,y[j],int(passed),int(passed and y[j]>tol+EPS),full,cost,t[best] if best>=0 else -1,s[best] if best>=0 else -1,int(t[j]>0 and s[j]>0),int((y<=tol+EPS).sum()),int((e<=tol+EPS).sum()),reserve,cap])
                    # Continuous unconstrained proxy, followed by exact sizing of the selected list.
                    # Ignoring m<=n gives a lower bound on the feasible integer sample.
                    denom=budget+(a/n).sum(1)
                    relax=np.divide(np.sqrt(a).sum(1)**2,denom,out=np.zeros_like(e),where=denom>0)
                    lower=np.maximum(relax,active.sum(1))
                    assert (lower<=M.sum(1)+1e-6).all()
                    elig=allowed&(e<=tol+EPS)
                    winner=np.argmin(np.where(elig,charge+lower,np.inf))
                    plan('joint',t>=0,M)
                    plan('marginfirst',e==np.min(e[allowed]),M)
                    plan('shortcut',np.arange(len(e))==winner,M)
                    plan('identity',np.arange(len(e))==1 if d[0].any() else np.arange(len(e))==0,M)
                    cert=0
                    if elig.any():
                        opt=(charge+M.sum(1))[elig].min()
                        cert=opt-(charge+lower)[winner]
                        assert cert>=-1e-6
                    for row in rows[-4:]:row.extend([anchor,sharp,cert,int(abs(np.bincount(g,weights=R)-q).sum()/2)])
    return rows

if __name__=='__main__':
    specs=[];dig=hashlib.sha256()
    for city,years in CITIES.items():
        for year in years:
            files=sorted(Path(sys.argv[1 if city=='warszawa' else -1]).glob(f'poland_{city}_{year}_?*.pb'))
            for f in files:dig.update(f.name.encode()+b'\0'+hashlib.sha256(f.read_bytes()).digest())
            if city!='zabrze':
                specs.extend((city,year,files,h) for h in range(4))
    assert dig.hexdigest()==EXPECTED
    with ProcessPoolExecutor(6) as pool:
        res=list(pool.map(run,specs))
    df=pd.DataFrame(sum(res,[]),columns='city year draw tol price ratio policy k menu left total t s sample areas forecast upper actual passflag error full cost full_t full_s mixed valid projected reserve cap anchor sharp certificate distance'.split())
    df.to_csv('bridge.csv',index=False,float_format='%.12g')
