"""Nontrivial verification stress test: the zero-contrast reference is infeasible."""
import csv, random, time, statistics as st
from pathlib import Path
from global_check import instance,metrics,menu,complete,solve,evaluate,run_plan,quality,best_quality,TOL

def main():
    rows=[]; i=0; seed=64000; start=time.perf_counter()
    while i<30:
        d=instance(seed,H=3,P=5,nrange=(120,240),pilot=360); rng=random.Random(seed+100000)
        d['X0']=frozenset(j for I in d['groups'] for j in rng.sample(I,2));tr=metrics(d['R'],d,d['score'])[0]
        if tr==0: seed+=1; continue
        d['B']=tr-1; d['eps']=rng.choice([.05,.10,.15]); d['ct']=rng.choice([5,20,50]);d['cf']=rng.choice([5,20,50]);d['a']=rng.choice([1,1.5,2]);M=menu(d);F,FX=complete(d);optimal=best_quality(d)
        for mode in ['fixed','scenario','calibrated']:
            t=time.perf_counter();res,leaves,nodes=solve(d,mode); seconds=time.perf_counter()-t
            rm=max((evaluate(x,d,mode) for x in M),key=lambda x:x[0]);assert res[0]+TOL>=rm[0]
            cost,ok,err=run_plan(res,d,F); mc,mok,merr=run_plan(rm,d,F)
            loss,regret,identity=quality(res,ok,FX,d,optimal);mloss,mregret,midentity=quality(rm,mok,FX,d,optimal);assert not identity and not midentity
            rows.append(dict(seed=seed,mode=mode,B=d['B'],eps=d['eps'],a=d['a'],ct=d['ct'],cf=d['cf'],N=sum(d['n']),pilot=sum(len(p) for p in d['pilot']),score=res[0],menu_score=rm[0],cost=cost,menu_cost=mc,complete=F,feasible=FX is not None,attempt=res[1] is not None,early=ok,false_approval=err,menu_attempt=rm[1] is not None,menu_early=mok,menu_false=merr,loss=loss,regret=regret,menu_loss=mloss,menu_regret=mregret,leaves=leaves,nodes=nodes,solver_seconds=seconds))
        i+=1;seed+=1
    path=Path(__file__).with_name('restricted_reference_results.csv')
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    for mode in ['fixed','scenario','calibrated']:
        r=[x for x in rows if x['mode']==mode];print(mode,'n',len(r),'feasible',sum(x['feasible'] for x in r),'attempt',sum(x['attempt'] for x in r),'early',sum(x['early'] for x in r),'false',sum(x['false_approval'] for x in r),'strict gain',sum(x['score']>x['menu_score']+TOL for x in r),'global score',round(st.mean(x['score'] for x in r),3),'menu score',round(st.mean(x['menu_score'] for x in r),3),'cost',round(st.mean(x['cost'] for x in r),3),'menu cost',round(st.mean(x['menu_cost'] for x in r),3),'complete',round(st.mean(x['complete'] for x in r),3),'mean saving pct',round(100*st.mean((x['complete']-x['cost'])/x['complete'] for x in r),2),'saving incl pilot pct',round(100*st.mean((x['complete']-x['cost'])/(x['complete']+x['pilot']) for x in r),2),'mean regret pp',round(100*st.mean(x['regret'] for x in r if x['regret']!=''),3),'mean menu regret pp',round(100*st.mean(x['menu_regret'] for x in r if x['menu_regret']!=''),3),'mean leaves',round(st.mean(x['leaves'] for x in r),1),'median sec',round(st.median(x['solver_seconds'] for x in r),4),'max sec',round(max(x['solver_seconds'] for x in r),4))
    print('elapsed',time.perf_counter()-start,'last seed',seed-1)
if __name__=='__main__': main()
