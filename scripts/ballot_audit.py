"""Audit district review places, not funding. See AUDIT.md for input provenance."""
from pathlib import Path
import math
import hashlib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from transfer_limits import chosen, distance

BASE = Path(__file__).resolve().parents[1]
OUT = BASE/'analysis'/'audit'
CACHE = BASE/'local_mobility'
SEED = 20261220
PIN = '654111ee2adc370573edb772f718e1c5ac87cfe1'


def hamilton(weights, k, sizes):
    raw = k*np.asarray(weights)/np.sum(weights)
    q = np.floor(raw).astype(int)
    q[np.argsort(q-raw, kind='stable')[:k-q.sum()]] += 1
    assert (q <= sizes).all() and q.sum() == k
    return q


def parse(file):
    rows = file.read_text(encoding='utf-8-sig').splitlines()
    i, j = rows.index('PROJECTS'), rows.index('VOTES')
    meta = dict(v.split(';', 1) for v in rows[2:i])
    assert meta['vote_type'] == 'approval' and int(meta['max_length']) == 15
    cols = rows[i+1].split(';')
    projects = [r.split(';') for r in rows[i+2:j]]
    ids = np.array([int(p[cols.index('project_id')]) for p in projects])
    votes = [int(p[cols.index('votes')]) for p in projects]
    keys = {p: z for z, p in enumerate(ids)}
    assert len(keys) == len(ids) == int(meta['num_projects'])
    col = rows[j+1].split(';').index('vote')
    # No voter identifiers or demographic variables enter the analysis.
    indices, ptr = [], [0]
    original = np.zeros(len(ids),int)
    for line in rows[j+2:]:
        v = line.split(';')[col].split(',')
        assert 1 <= len(v) <= 15
        for p in v:
            original[keys[int(p)]] += 1
        v = list(dict.fromkeys(v))  # one duplicated approval in Wola 2022
        indices.extend(keys[int(p)] for p in v)
        ptr.append(len(indices))
    n = len(ptr)-1
    assert n == int(meta['num_votes'])
    mat = csr_matrix((np.ones(len(indices), dtype=np.int32), indices, ptr), shape=(n,len(ids)))
    np.testing.assert_array_equal(original, votes)
    assert original.sum()-mat.nnz == int(file.name=="poland_warszawa_2022_wola.pb")
    return ids, mat


def ranked_path(values, g, q, ids, floor=None):
    """Nested lists X_0,...,X_D for strict pilot priorities, optionally with district floors."""
    order = np.lexsort((ids, -values))
    anchor = np.zeros(len(ids), bool)
    locked = np.zeros(len(ids), bool)
    for h, seats in enumerate(q):
        ind = order[g[order] == h]
        anchor[ind[:seats]] = True
        if floor is not None:
            locked[ind[:floor[h]]] = True
    add = order[~anchor[order]]
    drop = order[(anchor & ~locked)[order]][::-1]
    pos = np.argsort(order)
    n = min(len(add),len(drop))
    d = int((pos[add[:n]] < pos[drop[:n]]).sum())
    return anchor, add[:d], drop[:d]


def means(base, add, drop, value):
    return (base @ value + np.r_[0., np.cumsum(value[add]-value[drop])])/base.sum()


def rad(add, drop, g, m, n, k, alpha=.05, paired=True, weights=None):
    """Bound held-out loss minus validation loss, using independent district randomisations.
    n = ballots after pilot. m = validation size. Test is the n-m complement.
    """
    codes = np.arange(len(n))
    if paired:
        # Remaining part of path. Each ballot approves at most 15 projects.
        def count(indices):
            return np.cumsum((g[indices[::-1], None] == codes),axis=0)[::-1]
        span = np.minimum(count(add),15)+np.minimum(count(drop),15)
    else:
        span = np.full((len(add), len(n)), 30)
    scale = ((n/(n-m))**2)/m
    if weights is not None:
        scale *= weights**2
    return np.r_[np.sqrt(((span**2)@scale)*math.log(1/alpha)/2)/k, 0.]


def penalty(add, drop, g, m, n, k, samples, weights):
    """Simultaneous one-sided path bounds and a separate lower bound at zero.
    Pilot-only tuning, validation-only quadratic term. See AUDIT.md.
    """
    d = len(add)
    if d == 0:
        return np.zeros(1), 0.
    q0, qv, big = np.zeros((3,d))
    for h,(p,v) in enumerate(samples):
        plus, minus = np.where(g[add]==h)[0], np.where(g[drop]==h)[0]
        if len(plus)+len(minus)==0:
            continue
        pos = np.r_[plus,minus]
        perm = np.argsort(pos)[::-1]
        local = np.r_[add[plus],drop[minus]][perm]-np.where(g==h)[0][0]
        sign = np.where(perm<len(plus),1,-1)
        def series(a):
            return np.cumsum(a[:,local].toarray()*sign,axis=1)
        xp = series(p)
        centre = xp.mean(axis=0)
        err = ((series(v)-centre)**2).sum(axis=0)
        j = len(pos)-np.searchsorted(np.sort(pos),np.arange(d))
        a = n[h]/(k*m[h]*(n[h]-m[h]))
        if weights is not None:
            a *= weights[h]
        q0 += a*a*m[h]*np.r_[0.,xp.var(axis=0)][j]
        qv += a*a*np.r_[0.,err][j]
        width = sum(np.minimum(np.cumsum(sign==t),15) for t in (1,-1))
        big = np.maximum(big,a*np.r_[0.,width][j])
    def radius(delta):
        log = math.log(1/delta)
        inv = np.maximum(big*1.25,big+np.sqrt(q0/(2*log)))
        return log*inv + qv/(2*(inv-big))
    return np.r_[radius(.025/d),0.], radius(.025)[0]


def stop(loss, radius, eps):
    """Historical policy only: first index of a passing suffix."""
    reject = np.flatnonzero(loss + radius > eps + 1e-12)
    return (int(reject[-1])+1) if reject.size else 0


def hit(values, eps):
    return int(np.flatnonzero(values <= eps+1e-12)[0])


def split(blocks, seed, pilot=10, validation=30):
    rng = np.random.default_rng(seed)
    shares, ns, ms, samples = [], [], [], []
    for a in blocks:
        size = a.shape[0]
        u, v = size*pilot//100, size*validation//100
        assert u > 0 and v > 0 and u+v < size
        order = rng.permutation(size)
        samples.append((a[order[:u]],a[order[u:u+v]]))
        x = samples[-1][0].sum(axis=0).A1
        z = samples[-1][1].sum(axis=0).A1
        y = a.sum(axis=0).A1-x-z
        shares.append(np.vstack([x/u, z/v, y/(size-u-v)]))
        ns.append(size-u)
        ms.append(v)
    return (*np.hstack(shares), np.array(ns), np.array(ms), samples)


def evaluate(ids, g, q, pilot, val, test, n, m, samples, floor=None, weights=None):
    if weights is not None:
        pilot, val, test = [v*weights[g] for v in (pilot,val,test)]
    k = q.sum()
    a, add, drop = ranked_path(pilot,g,q,ids,floor)
    d = len(add)
    ref = a.copy()
    ref[add], ref[drop] = True, False
    assert d == distance(ref,a,g)
    if floor is None:
        assert np.array_equal(ref,chosen(pilot,k,ids))
    best, ai, di = ranked_path(test,g,q,ids,floor)
    ideal = means(best,ai,di,test)
    target = test[ref].mean()
    bound = target - np.pad(ideal,(0,max(0,d+1-len(ideal))),mode='edge')[:d+1]
    paths = []
    for score in [pilot,val,test]:
        curve = means(a,add,drop,score)
        paths.append(curve[-1]-curve)
    assert np.all(bound <= paths[-1]+1.e-10)
    r, lower = penalty(add,drop,g,m,n,k,samples,weights)
    bounded = rad(add,drop,g,m,n,k,alpha=.025/max(1,d),weights=weights)
    simple = rad(add,drop,g,m,n,k,alpha=.025/max(1,d),paired=False,weights=weights)
    assert np.all(bounded <= simple+1.e-12)
    return dict(bound=bound,pilot=paths[0],validation=paths[1],test=paths[2],
                radius=r,lower=lower,ranges=bounded,unpaired=simple,benchmark=target,headroom=ideal[-1]-target,
                nzero=int((np.bincount(g[ref], minlength=len(q))==0).sum()),
                ties=int((pilot == pilot[np.lexsort((ids,-pilot))[k-1]]).sum()))


def case(curve, eps):
    d = len(curve['test'])-1
    test = curve['test']
    best = hit(curve['bound'], eps)
    naive = hit(curve['pilot'], eps)
    empirical = hit(curve['validation'],eps)
    safe = hit(curve['validation']+curve['radius'],eps)
    worst = hit(curve['validation']+curve['unpaired'],eps)
    bonf = hit(curve['validation']+curve['ranges'],eps)
    assert best <= hit(test,eps) and empirical <= safe <= d and empirical <= bonf <= worst
    eligible = curve['validation'][0]-curve['lower'] > eps + 1e-12
    return dict(eligible=int(eligible),false_gate=int(eligible and test[0]<=eps),
                eligible_fail=int(eligible and test[safe]>eps+1e-12),
                valid0=curve['validation'][0],eps=eps,D=d,needed=best,first_rule=hit(test,eps),naive=naive,
                empirical=empirical,certified=safe,unpaired=worst,bonf=bonf,
                naive_fail=int(test[naive]>eps+1e-12),emp_fail=int(test[empirical]>eps+1e-12),
                cert_fail=int(test[safe]>eps+1e-12),issued_sum=int(eligible)*safe,
                cert_loss=test[safe],extra=safe-best,naive_loss=test[naive],
                ref=curve['benchmark'],headroom=curve['headroom'],zero=curve['nzero'],
                tie=curve['ties'],gain=test[0],widest=curve['radius'][0])

def run(directory, repeats=100):
    OUT.mkdir(exist_ok=True, parents=True)
    CACHE.mkdir(exist_ok=True)
    result, paths, instances, caps, integrity = [], [], [], [], hashlib.sha256()
    rivals, history = [], []
    for year in range(2020,2024):
        files = sorted(Path(directory).glob(f'poland_warszawa_{year}_?*.pb'))
        assert len(files)==18
        for f in files:
            integrity.update(f.name.encode()+b'\0'+hashlib.sha256(f.read_bytes()).digest())
        ids_by, blocks = zip(*(parse(f) for f in files))
        ids = np.concatenate(ids_by)
        assert np.unique(ids).size == len(ids)
        sizes = np.array(list(map(len, ids_by)))
        g = np.repeat(np.arange(len(files)), sizes)
        totals = np.array([b.shape[0] for b in blocks])
        full = np.concatenate([b.sum(axis=0).A1/b.shape[0] for b in blocks])
        instances.append(dict(year=year,projects=len(ids),ballots=totals.sum(),
                              approvals=sum(b.nnz for b in blocks),maximum=full.max(),
                              varying=sum(np.ptp(full[g==h])>0 for h in range(18)),
                              ceiling=int((full==1).sum())))
        current_year = []
        for draw in range(repeats):
            for pct in (10,1,30):
                pilot,val,test,n,m,samples = split(blocks,[SEED,year,draw],pct)
                for design,capacity in ([('main',20),('floor',20),('volume',20),('small',10),('large',30)]
                                        if pct==10 else [('main',20)]):
                    k = math.ceil(len(ids)*capacity/100)
                    q = hamilton(sizes,k,sizes)
                    floor = (q+1)//2 if design=='floor' else None
                    weights = totals/totals.max() if design=='volume' else None
                    c = evaluate(ids,g,q,pilot,val,test,n,m,samples,floor,weights)
                    keys = dict(year=year,draw=draw,design=design,pilot_pct=pct,k=k)
                    for eps in ((.005,.01,.02) if pct==10 and design=='main' else (.01,)):
                        result.append({**keys,**case(c,eps)})
                    if design=='main' and pct==10:
                        current = case(c,.01)
                        # Leave each later edition untouched while setting two historical policies.
                        needed = stop(c['test'],np.zeros(len(c['test'])),.01)
                        if history:
                            buf = max(0,max(h[0] for h in history))
                            fixed = max(h[1] for h in history)
                            adjusted = min(current['D'],current['naive']+math.ceil(buf*k-1e-11))
                            constant = min(current['D'],math.ceil(fixed*k-1e-11))
                            rivals.append(dict(year=year,draw=draw,buffer=adjusted,fixed=constant,
                                buffer_fail=int(c['test'][adjusted]>.01+1e-12),
                                fixed_fail=int(c['test'][constant]>.01+1e-12),
                                certified=current['certified'],cert_fail=current['cert_fail'],
                                naive=current['naive'],naive_fail=current['naive_fail']))
                        current_year.append(((needed-current['naive'])/k,needed/k))
                        for cap in (0,5,10,15,20,25,30,40):
                            b = math.ceil(k*cap/100)
                            j = min(b,len(c['test'])-1)
                            caps.append(dict(year=year,draw=draw,cap=cap,b=b,
                                infeasible=int(c['bound'][j]>.01+1e-12),
                                misses=int(c['bound'][j]<=.01+1e-12<c['test'][j]),
                                meets=int(c['test'][j]<=.01+1e-12),
                                certified=int(current['eligible'] and current['certified']<=b),
                                rule_loss=c['test'][j],best_loss=c['bound'][j]))
                        if draw==0:
                            paths.extend(dict(year=year,b=j,**{a:c[a][j] for a in
                                ['bound','pilot','validation','test','radius','ranges','unpaired']})
                                for j in range(len(c['test'])))
        history.extend(current_year)
        print(year,instances[-1],flush=True)
    assert integrity.hexdigest() == '383cd928d881c51b8b5152d0205bb8d5675d75648857a094151d2b710a8b32c0'
    def publish(t,name):
        t.to_csv(OUT/(name+'.csv'),float_format='%.10g',index=False)
    publish(pd.DataFrame(rivals).groupby('year').mean().drop(columns='draw').reset_index(),'warsaw_forward')
    publish(pd.DataFrame(instances),'warsaw_inputs')
    publish(pd.DataFrame(paths),'warsaw_paths')
    df = pd.DataFrame(result)
    df.to_csv(CACHE/'audit_draws.csv',index=False)
    keys = ['year','design','pilot_pct','k','eps']
    publish(df[df.draw==0].drop(columns='draw'),'warsaw_first')
    av = df.groupby(keys).mean().drop(columns='draw')
    for col in ('certified','needed','D'):
        for p in (5,95):
            av[col+str(p)] = df.groupby(keys)[col].quantile(p/100, interpolation='nearest')
    publish(av.reset_index(),'warsaw_means')
    cm = pd.DataFrame(caps)
    publish(cm.groupby(['year','cap','b']).mean().drop(columns='draw').reset_index(),'warsaw_caps')
    publish(cm[cm.draw==0].drop(columns='draw'),'warsaw_caps_first')


if __name__=='__main__':
    import sys
    run(sys.argv[1])
