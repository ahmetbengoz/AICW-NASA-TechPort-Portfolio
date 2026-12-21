"""Exploratory timing check. Run after panel_recheck; same input directory."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from panel_audit import CITIES, LIMIT, OUT, read_block, hamilton, SEED, EPS, publish
from panel_recheck import recount, upper, at_cap


def replay(args):
        city, year, folder = args
        rows = []
        files = sorted(Path(folder).glob(f'poland_{city}_{year}_?*.pb'))
        keys, blocks = zip(*(read_block(f,city) for f in files))
        ids = np.concatenate(keys)
        sizes = np.array(list(map(len,keys)))
        g = np.repeat(np.arange(len(files)),sizes)
        k = (len(g)+4)//5
        q = hamilton(sizes,k,sizes)
        full = np.concatenate([a.sum(axis=0).A1/a.shape[0] for a in blocks])
        budget = (k+9)//10
        for draw in range(100):
            seed = [SEED,year,draw]
            pilot,est,samples = recount(blocks,seed)
            ref = at_cap(pilot,ids,g,q,k)
            x = at_cap(pilot,ids,g,q,budget)
            counts = np.bincount(g[x],minlength=len(q))
            z = at_cap(est,ids,g,counts,0)
            delta = ref.astype(int)-z
            loss = full@delta/k
            pilot_loss = full@(ref.astype(int)-x)/k
            rng = np.random.default_rng(seed)
            pools = [a[rng.permutation(a.shape[0])] for a in blocks]
            for pct in [80,90,95]:
                for known_pct in [40,pct-5]:
                    fresh = []
                    for a,(known,original,T) in zip(pools,samples):
                        cut = T//10+T*(known_pct-10)//100
                        stop = T//10+T*(pct-10)//100
                        v = a[cut:stop]
                        assert 0 < cut < stop < T
                        if pct == 80 and known_pct==40:
                            assert (v!=original).nnz==0
                        fresh.append((a[:cut],v,T))
                    for lists in [1,3]:
                        hi = upper(delta,fresh,k,LIMIT[city],.05/lists)
                        rows.append(dict(city=city,edition=year,draw=draw,ok=int(loss<=.01+EPS),pilot_ok=int(pilot_loss<=.01+EPS),read_pct=pct,known_pct=known_pct,lists=lists,
                                    changes=int((z&~x).sum()),margin_pp=100*(.01-loss),
                                    upper_pp=100*hi,passes=int(hi<=.01+EPS)))
        return rows


def run(folder,other=None):
    from concurrent.futures import ProcessPoolExecutor
    jobs=[(city,year,folder if city=='warszawa' or not other else other)
          for city,years in CITIES.items() for year in years]
    with ProcessPoolExecutor(4) as pool:
        rows=[row for batch in pool.map(replay,jobs) for row in batch]
    d=pd.DataFrame(rows)
    key=['city','edition','draw']
    d=d.merge(pd.read_csv(OUT/'repair_draws.csv')[key+['local_swaps']],on=key,how='left',validate='many_to_one')
    d['rescue']=d.local_swaps.notna().astype(int)*d.ok
    d['confirmed']=d.rescue*d.passes
    d['wrong']=d.passes*(1-d.ok)
    d['open']=1-d.passes
    d['extra_read']=d.open*(100-d.read_pct)
    spec=['read_pct','known_pct','lists']
    assert not d.duplicated(key+spec).any()
    assert d.groupby(spec).size().eq(800).all()
    base=d.query('read_pct==80 and lists==3 and known_pct==40')
    assert base.rescue.sum()==84 and base.confirmed.sum()==2
    checks=pd.read_csv(OUT/'recheck.csv').query('cap_pct==10').set_index(key[:2])
    for src,dest in [('ok','local_ok'),('passes','local_support'),('changes','local_new'),('pilot_ok','pilot_ok')]:
        assert (base.groupby(key[:2])[src].sum()==checks[dest]).all()
    publish(d.groupby(key[:2]+spec)[['ok','passes','wrong','rescue','confirmed','open','extra_read']].sum().reset_index(),'timing')
    publish(base.query('rescue==1')[key+['changes','local_swaps','margin_pp','upper_pp']],'workload')
    print(d.groupby(spec)[['passes','wrong','confirmed','extra_read']].sum())
    print(d.query("edition==2023 and draw==0")[spec+['upper_pp']])


if __name__=='__main__':
    run(*sys.argv[1:])
