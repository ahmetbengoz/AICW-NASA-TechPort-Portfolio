"""Re-evaluate three fixed lists at each proposed cap on a fresh count."""
import math
import sys
from pathlib import Path

from panel_audit import (np, pd, CITIES, SEED, OUT, LIMIT, EPS, hamilton,
                         read_block, ranked_path, route_audit, publish, means)
from panel_controls import at_cap


def recount(blocks, seed):
    """Same permutation as split(10,30); reserve the next ~40% for checks."""
    rng = np.random.default_rng(seed)
    samples, pilot, estimate = [], [], []
    for a in blocks:
        T = a.shape[0]
        u, v, w = T//10, T*30//100, T*70//100
        order = rng.permutation(T)
        p, z = a[order[:u]], a[order[u:u+v]]
        first = p.sum(axis=0).A1
        pilot.append(first/u)
        estimate.append((first+(T-u)*(z.sum(axis=0).A1/v))/T)
        samples.append((a[order[:u+v]], a[order[u+v:u+w]], T))
        assert 0 < u < u+v < u+w < T
    return np.concatenate(pilot), np.concatenate(estimate), samples


def upper(delta, samples, k, limit, tail=.05/3):
    """Appendix B conditional on all ballots used to choose the lists."""
    M = V = Q = total = 0.
    start = 0
    for known, fresh, T in samples:
        d = delta[start:start+known.shape[1]]
        start += known.shape[1]
        if not d.any():
            continue
        u, m = known.shape[0], fresh.shape[0]
        n = T-u
        a = n/(k*T*m)
        W = min(limit,(d>0).sum()) + min(limit,(d<0).sum())
        M = max(M, a*W)
        j = np.flatnonzero(d)
        prev, obs = known[:,j]@d[j], fresh[:,j]@d[j]
        V += a*a*m*prev.var()
        Q += a*a*((obs-prev.mean())**2).sum()
        total += (prev.sum()+n*obs.mean())/(k*T)
    assert start == len(delta)
    if not M:
        return 0.
    s = math.log(1/tail)
    t = max(1.25*M, M+math.sqrt(V/(2*s)))
    return total+s*t+Q/(2*(t-M))


def replay(city, year, folder):
    files = sorted(Path(folder).glob(f'poland_{city}_{year}_?*.pb'))
    keys, blocks = zip(*(read_block(f, city) for f in files))
    ids = np.concatenate(keys)
    sizes = np.array(list(map(len, keys)))
    g = np.repeat(np.arange(len(files)), sizes)
    k = math.ceil(len(g)/5)
    q = hamilton(sizes, k, sizes)
    full = np.concatenate([a.sum(axis=0).A1/a.shape[0] for a in blocks])
    best = means(*ranked_path(full,g,q,ids),full)
    rows = []
    for draw in range(100):
        pilot, est, samples = recount(blocks,[SEED,year,draw])
        a, add, drop = ranked_path(pilot,g,q,ids)
        ref = at_cap(pilot,ids,g,q,k)
        path = means(a,add,drop,full)
        target = path[-1]-.01
        for pct in range(5,31,5):
            budget = math.ceil(k*pct/100)
            x = at_cap(pilot,ids,g,q,budget)
            counts = np.bincount(g[x],minlength=len(q))
            local = at_cap(est,ids,g,counts,0)
            both = at_cap(est,ids,g,q,budget)
            assert np.array_equal(np.bincount(g[local],minlength=len(q)),counts)
            assert np.abs(np.bincount(g[both],minlength=len(q))-q).sum() <= 2*budget
            possible = best[min(budget,len(best)-1)] >= target-EPS
            passes = path[:budget+1].max() >= target-EPS
            miss = int(possible and not passes)
            row = dict(city=city,edition=year,cap_pct=pct,draw=draw,miss=miss,
                       same=0,earlier=0,other=0,feasible=int(possible),path=int(passes))
            if miss:
                fixed, swaps, along = route_audit(a,add,drop,g,full,budget,.01)
                row['same' if swaps>=0 else 'earlier' if along<=.01+EPS else 'other'] = 1
            for name, z in [('pilot',x),('local',local),('both',both)]:
                limit = upper(ref.astype(int)-z,samples,k,LIMIT[city])
                ok = int(full[z].mean()>=target-EPS)
                support = int(limit<=.01+EPS)
                assert not ok or possible
                row[name+'_ok'] = ok
                row[name+'_new'] = int((z & ~x).sum())
                row[name+'_loss'] = int(row['pilot_ok'] and not ok)
                row[name+'_rescue'] = miss*ok
                row[name+'_support'] = support
                row[name+'_wrong'] = support*(1-ok)
                row[name+'_confirmed'] = miss*support*ok
            assert row['local_rescue']<=row['same']
            row['either_confirmed'] = max(row['local_confirmed'],row['both_confirmed'])
            rows.append(row)
    return rows


def run(folder, other=None):
    rows = []
    for city, years in CITIES.items():
        for year in years:
            rows.extend(replay(city,year,folder if city=='warszawa' or not other else other))
            print(city,year,flush=True)
    d = pd.DataFrame(rows)
    keys = ['city','edition','cap_pct']
    totals = d.drop(columns='draw').groupby(keys).sum().reset_index()
    truth = pd.read_csv(OUT/'decisions.csv')
    expected = truth[truth.truth=='another list only'].groupby(keys).n.sum()
    check = totals.set_index(keys)
    assert (check.miss==expected.reindex(check.index,fill_value=0)).all()
    control = pd.read_csv(OUT/'controls.csv').sort_values(['city','edition'])
    main = totals[totals.cap_pct==10]
    for x,y in [('pilot_ok','original'),('local_ok','within'),('both_ok','update'),
                ('local_new','changed_within'),('both_new','changed_update')]:
        np.testing.assert_allclose(main[x].values,100*control[y].values)
    publish(totals,'recheck')


if __name__ == '__main__':
    run(*sys.argv[1:])
