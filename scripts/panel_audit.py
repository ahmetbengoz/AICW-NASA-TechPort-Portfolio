"""Finite-pool review-slot audit. Usage and conventions: PANEL.md."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse
import hashlib
import math
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from ballot_audit import hamilton, ranked_path, means, split, stop, SEED, BASE, CACHE
OUT = BASE/'analysis'/'panel'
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


def moments(add,drop,g,k,samples,n,m,limit):
    """Pilot scales, validation residuals, worst increment and range proxy per proposal."""
    d=len(add)
    p,v,M,R=np.zeros((4,d))
    for h,(p0,v0) in enumerate(samples):
        plus,minus=np.flatnonzero(g[add]==h),np.flatnonzero(g[drop]==h)
        pos=np.r_[plus,minus]
        if not len(pos):
            continue
        perm=np.argsort(pos)[::-1]
        js=np.r_[add[plus],drop[minus]][perm]-np.flatnonzero(g==h)[0]
        sign=np.where(perm<len(plus),1.,-1.)
        def series(z):
            return np.cumsum(z[:,js].toarray()*sign,axis=1)
        xp=series(p0)
        cv=xp.mean(axis=0)
        qv=((series(v0)-cv)**2).sum(axis=0)
        which=len(pos)-np.searchsorted(np.sort(pos),np.arange(d))
        a=n[h]/(k*m[h]*(n[h]+p0.shape[0]))
        p+=a*a*m[h]*np.r_[0.,xp.var(axis=0)][which]
        v+=a*a*np.r_[0.,qv][which]
        width=sum(np.minimum(np.cumsum(sign==t),limit) for t in (1,-1))
        z=a*np.r_[0.,width][which]
        M=np.maximum(M,z)
        R+=m[h]*z*z
    return p,v,M,R


def radius(mo,delta,method='variation'):
    p,v,M,R=mo
    s=np.log(1/delta)
    if method=='range':
        return np.r_[np.sqrt(s*R/2),0.]
    t=np.maximum(1.25*M,M+np.sqrt(p/(2*s)))
    return np.r_[s*t+v/(2*(t-M)),0.]


def freeze(ids,g,q,pilot,val,n,m,samples,limit,floor):
    anchor,add,drop=ranked_path(pilot,g,q,ids,floor)
    k=q.sum()
    mo=moments(add,drop,g,k,samples,n,m,limit)
    def loss(scores):
        v=means(anchor,add,drop,scores)
        return v[-1]-v
    ns=np.array([p.shape[0] for p,v in samples])
    estimate=(ns[g]*pilot+n[g]*val)/(ns[g]+n[g])
    return anchor,add,drop,loss(pilot),loss(estimate),mo


def band(validation,mo,alpha=.05,lower_share=.5,method='variation'):
    d=max(1,len(validation)-1)
    return (validation-radius(mo,alpha*lower_share/d,method),
            validation+radius(mo,alpha*(1-lower_share)/d,method))


def first(x,eps):
    return int(np.flatnonzero(x<=eps+EPS)[0])


def policy(lower,upper,eps,b,gate=None):
    """No test argument. In the main design the same eps defines both gates."""
    j,c=first(lower,eps),first(upper,eps)
    gate=eps if gate is None else gate
    if lower[0]<=gate+EPS:
        code='retain'
    elif c<=b:
        code='support'
    elif j>b:
        code='exclude'
    else:
        code='open'
    return j,c,code


def ordered(estimate,mo,eps,alpha=.05,lower_share=.5,method='variation'):
    """One tolerance fixed BEFORE validation. Stop each directional scan at first nonpass."""
    low=estimate-radius(mo,alpha*lower_share,method)
    high=estimate+radius(mo,alpha*(1-lower_share),method)
    j=first(low,eps)
    c=stop(high,np.zeros(len(high)),eps)
    return j,c


def decide(j,c,b):
    if j==0:
        return 'retain'
    if c<=b:
        return 'support'
    if j>b:
        return 'exclude'
    return 'open'


def route_audit(anchor,add,drop,g,full,cap,eps):
    """Hindsight only: can local reordering repair the counts at this cap?
    Returns minimum shortfall at these counts, minimum within-group swaps
    (-1 if no repair) and best shortfall over ANY path count vector up to cap.
    """
    k=int(anchor.sum())
    r=anchor.copy()
    r[add],r[drop]=True,False
    ref=full[r].sum()
    z=anchor.copy()
    z[add[:cap]],z[drop[:cap]]=True,False
    q=np.bincount(g[anchor],minlength=g.max()+1)
    prefixes=[]
    gains=[]
    for h in range(len(q)):
        local=g==h
        prefixes.append(np.r_[0.,np.cumsum(np.sort(full[local])[::-1])])
        take=np.sort(full[local&z])
        other=np.sort(full[local&~z])[::-1]
        l=min(len(take),len(other))
        gains.extend(x for x in other[:l]-take[:l] if x>0)
    fixed=np.r_[0.,np.cumsum(sorted(gains,reverse=True))]
    losses=(ref-full[z].sum()-fixed)/k
    feasible=np.flatnonzero(losses<=eps+EPS)
    swaps=int(feasible[0]) if len(feasible) else -1
    val=sum(p[n] for p,n in zip(prefixes,q))
    highest=val
    for a,d in zip(add[:cap],drop[:cap]):
        src,dest=g[d],g[a]
        assert src!=dest
        val+=prefixes[src][q[src]-1]-prefixes[src][q[src]]
        val+=prefixes[dest][q[dest]+1]-prefixes[dest][q[dest]]
        q[src]-=1
        q[dest]+=1
        highest=max(highest,val)
    assert abs((ref-val)/k-losses[-1])<1e-10
    return losses[-1],swaps,(ref-highest)/k


def staged(blocks,seed,ids,g,q,limit,b,lv,mo,loss,H,P):
    """Plan two looks before validation. Spend .025 per look across both directions."""
    u,v,_,n,m,samples=split(blocks,seed,10,70)
    _,add,_,_,lv2,mo2=freeze(ids,g,q,u,v,n,m,samples,limit,None)
    assert len(add)+1==len(lv)
    j1,c1=ordered(lv,mo,.01,.025)
    j2,c2=ordered(lv2,mo2,.01,.025)
    jl,cl=ordered(lv2,mo2,.01,.05)
    a1,a2=decide(j1,c1,b),decide(j2,c2,b)
    extra=a1=='open'
    final=a2 if extra else a1
    j,c=(j2,c2) if extra else (j1,c1)
    end=stop(loss,np.zeros(len(loss)),.01)
    incorrect=int(j1>P or c1<end or j2>P or c2<end)
    size=np.array([z.shape[0] for z in blocks])
    first_n=(size*10//100+size*30//100).sum()
    delta=(size*70//100-size*30//100).sum()
    row=dict(J1=j1,C1=c1,J2=j2,C2=c2,more=int(extra),
             extra_ballots=delta*int(extra),read=first_n+delta*int(extra),total=size.sum(),
             wrong_any=incorrect,final_J=j,final_C=c,
             H=H,P=P,B=b,
             remaining_pass=int(final=='open' and P<=b),
             remaining_miss=int(final=='open' and P>b),
             save=int(final=='support')*(b-c))
    for label in ('retain','open','exclude','support'):
        row['early_'+label]=int(a1==label)
        row['new_'+label]=int(extra and a2==label)
        row['final_'+label]=int(final==label)
        row['late_only_'+label]=int(decide(jl,cl,b)==label)
    return row


def replay(args):
    city,year,files=args
    idsets,blocks=zip(*(read_block(f,city) for f in files))
    ids=np.concatenate(idsets)
    assert len(np.unique(ids))==len(ids)
    sizes=np.array(list(map(len,idsets)))
    g=np.repeat(np.arange(len(files)),sizes)
    root=dict(city=city,edition=year)
    counts=dict(**root,areas=len(files),projects=len(ids),ballots=sum(b.shape[0] for b in blocks),
                marks=sum(b.nnz for b in blocks),one_project=int((sizes==1).sum()),limit=LIMIT[city])
    allrows,curves,alphas,looks=[],[],[],[]
    full=np.concatenate([a.sum(axis=0).A1/a.shape[0] for a in blocks])
    for draw in range(100):
        for u,w in [(10,30)]+([(5,15),(20,40)] if draw<20 else []):
            pilot,val,test,n,m,samples=split(blocks,[SEED,year,draw],u,w)
            for capacity,floored in ([(20,0),(10,0),(30,0)] if draw<20 else [(20,0)])+([(20,1)] if u==10 else []):
                k=math.ceil(len(g)*capacity/100)
                q=hamilton(sizes,k,sizes)
                floor=(q+1)//2 if floored else None
                a,add,drop,lp,lv,mo=freeze(ids,g,q,pilot,val,n,m,samples,LIMIT[city],floor)
                lo,hi=band(lv,mo)
                one=radius(mo,.025)
                assert np.all(one<=hi-lv+EPS)
                d=len(add)
                r=a.copy()
                r[add],r[drop]=True,False
                assert (np.maximum(np.bincount(g[r],minlength=len(q))-q,0)).sum()==d
                b=math.ceil(.1*k)
                cap=min(b,d)
                # Only evaluation below this point uses held-out outcomes.
                ns=np.array([p.shape[0] for p,v in samples])
                np.testing.assert_allclose(full,(ns[g]*pilot+m[g]*val+(n[g]-m[g])*test)/(n[g]+ns[g]),atol=1.e-12)
                path=means(a,add,drop,full)
                loss=path[-1]-path
                opt=means(*ranked_path(full,g,q,ids,floor),full)
                best=path[-1]-np.pad(opt,(0,max(0,d+1-len(opt))),mode='edge')[:d+1]
                assert np.all(best<=loss+1e-10)
                keys=dict(**root,draw=draw,pilot=u,validation=w,capacity=capacity,floor=floored,k=k,D=d)
                main=(u==10 and capacity==20 and not floored)
                if main:
                    if draw==0:
                        curves.extend(dict(**root,b=i,lower=l,upper=h,estimate=va,full=te,fixed_upper=va+one[i],
                                           pilot=pi,best=be,fixed_lower=va-one[i],low_min=lo[:i+1].min(),up_min=hi[:i+1].min())
                            for i,(l,h,va,te,pi,be) in enumerate(zip(lo,hi,lv,loss,lp,best)))
                    for alpha,share,kind in [(.05,.5,'variation'),(.01,.5,'variation'),(.10,.5,'variation'),
                                             (.05,.2,'variation'),(.05,.8,'variation'),(.05,.5,'range')]:
                        l,h=band(lv,mo,alpha,share,kind)
                        j,c,state=policy(l,h,.01,b)
                        sj,sc=ordered(lv,mo,.01,alpha,share,kind)
                        scode=decide(sj,sc,b)
                        act=first(loss,.01)
                        suff=stop(loss,np.zeros(d+1),.01)
                        alphas.append(dict(ordered_J=sj,ordered_C=sc,
                            ordered_bad=int(sj>act or sc<suff),ordered_gate=int(sj>0),
                            ordered_support=int(scode=='support'),ordered_exclude=int(scode=='exclude'),
                            ordered_open=int(scode=='open'),**root,draw=draw,alpha=alpha,lower_share=share,method=kind,
                            C=c,J=j,passed=int(l[0]>.01+EPS),support=int(state=='support'),
                            exclude=int(state=='exclude'),open=int(state=='open'),
                            outside=int(np.any((loss<l-EPS)|(loss>h+EPS)))))
                for tol in (0.005,.01,.02):
                    j,c,state=policy(lo,hi,tol,b)
                    p,H=first(loss,tol),first(best,tol)
                    naive=first(lp,tol)
                    assert H<=p and j<=c
                    now=first(lv,tol)
                    sj,sc=ordered(lv,mo,tol)
                    scode=decide(sj,sc,b)
                    suff=stop(loss,np.zeros(d+1),tol)
                    row=dict(ordered_J=sj,ordered_C=sc,ordered_bad=int(sj>p or sc<suff),
                        ordered_support=int(scode=='support'),ordered_exclude=int(scode=='exclude'),
                        ordered_open=int(scode=='open'),ordered_retain=int(scode=='retain'),
                        ordered_copy=int(sc==d),ordered_loss=loss[sc],
                        ordered_gain=int(sc<c),ordered_cost=int(sc>c),**keys,tol=tol,B=b,H=H,P=p,J=j,C=c,eligible=int(lo[0]>tol+EPS),
                        naive=naive,naive_fail=int(loss[naive]>tol+EPS),plain=now,plain_fail=int(loss[now]>tol+EPS),
                        never=int(H>b),miss=int(H<=b and loss[cap]>tol+EPS),pass_cap=int(loss[cap]<=tol+EPS),
                        possible=int(p<=b),shortfall=loss[cap],oracle=best[cap],ref=path[-1],
                        gate_lower=lo[0],gap0=loss[0],safety=c-p,ranking=p-H,
                        support=int(state=='support'),exclude=int(state=='exclude'),open=int(state=='open'),
                        retain=int(state=='retain'),cert_fail=int(loss[c]>tol+EPS),
                        false_exclusion=int(state=='exclude' and p<=b),bad_gate=int(lo[0]>tol+EPS and loss[0]<=tol+EPS),
                        band_low=lo[:cap+1].min(),band_high=hi[:cap+1].min(),
                        suffix=stop(loss,np.zeros(d+1),tol),
                        unsupported_at_cap=int(loss[cap]<=tol+EPS and state!='support'),
                        dropped=int(np.sum(np.bincount(g[r],minlength=len(q))==0)),
                        vacant=int(np.sum(q==0)),copy=int(c==d),
                        path_miss=int(H<=b and p>b),at_cap_only=int(p<=b and loss[cap]>tol+EPS))
                    if main and tol==.01:
                        looks.append(dict(**root,draw=draw,**staged(blocks,[SEED,year,draw],ids,g,q,LIMIT[city],
                                                  b,lv,mo,loss,H,p)))
                        if H<=b<p or draw==0:
                            fixed,swaps,along=route_audit(a,add,drop,g,full,cap,tol)
                            row.update(local_loss=fixed,local_swaps=swaps,along_loss=along)
                            assert best[cap]<=along+1e-10 and along<=fixed+1e-10 and fixed<=loss[cap]+1e-10
                        row['test_curve']=loss
                        for z in [0,5,10,15,20]:
                            row['ordered_gate'+str(z)]=int(lv[0]-one[0]>z/1000+EPS)
                        row['false_path_exclusion']=int(sj>b and p<=b)
                        row['possible_other']=int(sj>b and H<=b)
                        row['starts_before']=int(p<suff)
                        row['local_upper']=lv+one
                        row['local_gate']=lv[0]-one[0]>.01+EPS
                        row['zero_ok']=int(hi[0]<=tol+EPS)
                        row['base_uncertain']=int(lo[0]<=tol+EPS<hi[0])
                        for z in (5,10,15,20,25,30):
                            x=min(d,math.ceil(k*z/100))
                            typ=policy(lo,hi,tol,x)[2]
                            for tag in ['support','exclude','open','retain']:
                                row[tag+str(z)]=int(typ==tag)
                            for code in ('support','exclude','open','retain'):
                                row['ord_'+code+str(z)]=int(decide(sj,sc,x)==code)
                            fixed=(lv[0]-one[0]>tol+EPS and lv[x]+one[x]<=tol+EPS)
                            row['single'+str(z)]=int(fixed)
                            row['wrong_single'+str(z)]=int(fixed and loss[x]>tol+EPS)
                            row['possible'+str(z)]=int(p<=x)
                            row['pass'+str(z)]=int(loss[x]<=tol+EPS)
                            row['feasible'+str(z)]=int(H<=x)
                        for z in (0,5,10,15,20):
                            row['gate'+str(z)]=int(lo[0]>z/1000+EPS)
                    allrows.append(row)
    print(city,year,counts,flush=True)
    return counts,allrows,curves,alphas,looks

def publish(frame,name):
    frame.to_csv(OUT/(name+'.csv'),float_format='%.10g',index=False)


def run(directory,workers=3,other=None):
    OUT.mkdir(exist_ok=True,parents=True)
    CACHE.mkdir(exist_ok=True,parents=True)
    specs=[]
    dig=hashlib.sha256()
    for city,years in CITIES.items():
        location=Path(directory if city=='warszawa' or not other else other)
        for year in years:
            files=sorted(location.glob(f'poland_{city}_{year}_?*.pb'))
            for f in files:
                dig.update(f.name.encode()+b'\0'+hashlib.sha256(f.read_bytes()).digest())
            specs.append((city,year,files))
    assert dig.hexdigest()==EXPECTED
    with ProcessPoolExecutor(max_workers=workers) as pool:
        result=list(pool.map(replay,specs))
    counts,rows,paths,stats,looks=zip(*result)
    key=['city','edition']
    stage=pd.DataFrame(sum(looks,[]))
    publish(stage.groupby(key).mean(numeric_only=True).drop(columns='draw').reset_index(),'staged')
    publish(stage.query('draw==0'),'staged_first')
    publish(pd.DataFrame(counts),'inputs')
    publish(pd.DataFrame(sum(paths,[])),'paths')
    draws=pd.DataFrame(sum(rows,[]))
    draws.drop(columns=['test_curve','local_upper']).to_csv(CACHE/'panel_draws.csv',index=False)
    m=draws.query('pilot==10 & capacity==20 & floor==0 & tol==.01').copy()
    keep=key+['draw','k','B','H','P','J','C','ordered_J','ordered_C','D','gate_lower','gap0','band_low','band_high','shortfall','oracle','naive','plain','retain','support','exclude','open']
    audit=draws.query('pilot==10 & capacity==20 & floor==0')
    metrics=['ordered_J','ordered_C','ordered_bad','ordered_retain','ordered_support','ordered_exclude','ordered_open','ordered_copy','H','P','J','C','D','eligible','naive_fail','cert_fail']
    publish(audit.groupby(key+['tol'])[metrics].mean().reset_index(),'tolerances')
    publish(draws[draws.ordered_bad.eq(1) | draws.cert_fail.eq(1) | draws.bad_gate.eq(1) | draws.false_exclusion.eq(1)][keep+['pilot','validation','capacity','tol','floor','suffix','ordered_bad','cert_fail','bad_gate','false_exclusion']],'exceptions')
    crosstab=[]
    for z in [5,10,15,20,25,30]:
        h=m.copy()
        h['verdict']=np.select([h['ord_support'+str(z)]==1,h['ord_exclude'+str(z)]==1,h['ord_retain'+str(z)]==1],
                               ['support','exclude','retain'],default='open')
        h['truth']=np.select([h['possible'+str(z)]==1,h['feasible'+str(z)]==1],
                             ['path succeeds','another list only'],default='impossible')
        h['cap_pct']=z
        crosstab.append(h.groupby(['city','edition','cap_pct','verdict','truth']).size().reset_index(name='n'))
    publish(pd.concat(crosstab),'decisions')
    repair=m[(m.H<=m.B)&(m.B<m.P)].copy()
    repair['verdict']=np.where(repair.ordered_exclude==1,'exclude','open')
    repair['repair']=np.select([repair.local_swaps>=0,repair.along_loss<=.01+EPS],
                               ['same counts','earlier counts'],default='different route')
    publish(repair.groupby(['city','edition','verdict','repair']).size().reset_index(name='n'),'repair')
    publish(repair[['city','edition','draw','B','H','P','ordered_J','ordered_C','shortfall','local_loss','local_swaps','along_loss','oracle','verdict','repair']],'repair_draws')
    publish(m[keep+['local_loss','local_swaps','along_loss']].query('draw==0'),'first')
    publish(m.drop(columns=['local_loss','local_swaps','along_loss']).groupby(key).mean(numeric_only=True).drop(columns='draw').reset_index(),'editions')
    publish(pd.DataFrame(sum(stats,[])).groupby(key+['method','alpha','lower_share']).mean(numeric_only=True).drop(columns='draw').reset_index(),'error_budget')
    fields=['H','P','C','D','J','eligible','naive_fail','cert_fail','bad_gate','false_exclusion',
            'never','miss','pass_cap','support','exclude','open','retain','vacant','dropped','copy','ordered_J','ordered_C','ordered_support','ordered_exclude','ordered_open','ordered_retain','ordered_bad','ordered_copy']
    publish(draws.query('draw<20 & floor==0').groupby(['city','pilot','validation','capacity','tol'])[fields].mean().reset_index(),'grid')
    publish(draws.query('pilot==10 & capacity==20 & tol==.01').groupby(key+['floor'])[fields].mean().reset_index(),'floor')
    new=[]
    for city,db in m.groupby('city'):
        for year in sorted(db.edition.unique())[1:]:
            hist=db[db.edition<year]
            f=max(0,((hist.suffix-hist.naive)/hist.k).max())
            # Reconstruct the losses at the two historical counts from cached paths.
            sub=db[db.edition==year]
            for z in sub.itertuples():
                buf=min(z.D,z.naive+math.ceil(f*z.k-1e-11))
                fixed=min(z.D,math.ceil((hist.suffix/hist.k).max()*z.k-1e-11))
                loss=z.test_curve
                new.append(dict(city=city,edition=year,draw=z.draw,allowance=f,buffer=buf,
                    fixed=fixed,buffer_fail=int(loss[buf]>.01+EPS),fixed_fail=int(loss[fixed]>.01+EPS),
                    C=z.C,cert_fail=z.cert_fail,eligible=z.eligible,naive=z.naive,naive_fail=z.naive_fail,
                    history_only_miss=int(loss[buf]>.01+EPS and z.cert_fail==0),
                    ordered_C=z.ordered_C,ord_extra=z.ordered_C-buf,
                    ord_pass20=int(z.ordered_C<=math.ceil(.2*z.k) and z.ordered_J>0 and loss[z.ordered_C]<=.01+EPS),
                    raw_extra=z.C-buf,issued_extra=(z.C-buf if z.eligible else np.nan),
                    buffer_valid=int(z.local_gate and z.local_upper[buf]<=.01+EPS),
                    buffer_pass20=int(buf<=math.ceil(.2*z.k) and loss[buf]<=.01+EPS),
                    C_pass20=int(z.C<=math.ceil(.2*z.k) and z.eligible and loss[z.C]<=.01+EPS)))
    publish(pd.DataFrame(new).groupby(key).mean(numeric_only=True).drop(columns='draw').reset_index(),'history')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('directory')
    parser.add_argument('--other')
    parser.add_argument('--workers',type=int,default=3)
    run(**vars(parser.parse_args()))

