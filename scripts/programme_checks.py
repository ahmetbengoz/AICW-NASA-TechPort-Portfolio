"""Deletion sensitivity and alternative evaluation strata for the attainment contrast."""
from audit_shortlists import (samples, plans, policies, allocate, quota, components, OUT, SEED,
                              np, pd, math, ProcessPoolExecutor)
import argparse


def refit(omitted):
    d = samples()[2]
    rows = []
    for mode,j,tr,te in plans(d):
        if mode!='random' or j>5:
            break
        train = d.iloc[tr].loc[lambda t:t.programTitle!=omitted].reset_index(drop=True)
        test = d.iloc[te].loc[lambda t:t.programTitle!=omitted].reset_index(drop=True)
        scores, *_ = policies(train,test,'trl_goal_attainment',mode,SEED+19999+j)
        y = test.trl_goal_attainment.to_numpy()
        g = test.programTitle.to_numpy()
        k = math.ceil(.2*len(y))
        for rule in ('forest','additive'):
            score = scores[rule]
            total,mix,within = components(y,g,allocate(score,k))
            rows.append(dict(omitted=omitted,rule=rule,fold=j,n=len(test),k=k,
                             lift=total,mix=mix,within=within,proportional=quota(score,g,k)@y/k-y.mean()))
    return rows


def stratified():
    d = samples()[2].set_index('projectId')
    table = pd.read_csv(OUT/'allocations.csv')
    rows = []
    for (outcome,fold,rule),frame in table.query('design=="random"').groupby(['outcome','fold','rule']):
        test = d.loc[frame.project_id]
        y = frame.observed.to_numpy()
        mass = frame.pooled.to_numpy()
        k = round(mass.sum())
        for col in (['programTitle'],['planned_trl_gain'],['programTitle','planned_trl_gain']):
            groups = test.groupby(col).ngroup().to_numpy()
            lift,mix,within = components(y,groups,mass)
            opt = np.zeros(len(y))
            for group in np.unique(groups):
                ix = groups == group
                slots = min(float(ix.sum()),round(mass[ix].sum(),10))
                if slots > 0:
                    opt[ix] = allocate(y[ix],slots)
            upper = components(y,groups,opt)[2]
            assert within <= upper+1e-8
            rows.append(dict(outcome=outcome,fold=fold,rule=rule,strata='+'.join(col),
                             lift=lift,mix=mix,within=within,upper=upper))
    df = pd.DataFrame(rows)
    df.groupby(['outcome','rule','strata'])[['lift','mix','within','upper']].mean().to_csv(
        OUT/'strata.csv',float_format='%.8f')


def run(workers=3):
    stratified()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        data = pd.DataFrame([row for rows in pool.map(refit, sorted(samples()[2].programTitle.unique()))
                             for row in rows])
    data.to_csv(OUT/'deletion_folds.csv',index=False)
    data.groupby(['omitted','rule'])[['lift','mix','within','proportional']].mean().to_csv(
        OUT/'deletion.csv', float_format='%.8f')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=3)
    run(parser.parse_args().workers)
