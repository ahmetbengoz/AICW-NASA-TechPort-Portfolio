"""Reproduce bridge.py with exact pruning. Read the same pinned inputs."""
import numpy as np

def screen(mask,fees,lower,exact,limit,price=1):
    # exact(j) returns the integer reads required for j. Ties follow menu order.
    lb=fees+price*np.ceil(lower-1e-7)
    order=np.flatnonzero(mask)
    order=order[np.argsort(lb[order],kind='stable')]
    best=(limit,-1)
    calls=0
    for i in order:
        if (lb[i],i)>=best:break
        calls+=1
        best=min(best,(fees[i]+price*exact(i),i))
    return best,calls,len(order)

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
            # Independent check on the integer sizes requested by the screened solver.
            from run import allocate
            def reads(i):
                return int(allocate(np.sqrt(a[i]),n,budget[i]).sum())
            for price,ratio in [(100,1)]:
                charge=price*(t+ratio*(t+s))
                for cap in [.2]:
                    allowed=t<=math.ceil(k*cap)
                    # Continuous unconstrained proxy, followed by exact sizing of the selected list.
                    # Ignoring m<=n gives a lower bound on the feasible integer sample.
                    denom=budget+(a/n).sum(1)
                    relax=np.divide(np.sqrt(a).sum(1)**2,denom,out=np.zeros_like(e),where=denom>0)
                    lower=np.maximum(relax,active.sum(1))

                    elig=allowed&(e<=tol+EPS)
                    ans,calls,length=screen(elig,charge,lower,reads,n.sum())
                    if ans[1]>=0:
                        assert int((d[ans[1]]>0).sum())==int((d[ans[1]]<0).sum())
                    rows.append((city,year,draw,anchor,tol,length,calls,int(ans[1]>=0),ans[0],ans[1]))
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
    df=pd.DataFrame(sum(res,[]),columns='city year draw anchor tol eligible calls attempt value winner'.split())
    base=pd.read_csv('bridge.csv').query('policy=="joint"')
    check=df.merge(base,on=['city','year','draw','anchor','tol'],validate='one_to_one')
    expected=np.where(check.forecast.notna(),np.minimum(check.left,100*(2*check.t+check.s)+check['sample']),check.left)
    assert len(check)==7200 and np.array_equal(expected,check.value)
    assert np.array_equal(expected<check.left,check.attempt)
    df.to_csv('screen.csv',index=False)
    print(df.groupby(['anchor','tol']).sum(numeric_only=True)[['eligible','calls','attempt']])
