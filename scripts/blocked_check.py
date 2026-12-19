#!/usr/bin/env python3
"""Conditional diagnostic: re-fit the direct forest for each restricted shuffle.

Tests joint exchangeability of attainment within programme-by-gain cells,
conditional on the fixed design. The result is a sensitivity diagnostic, not a causal test.
"""
from audit_shortlists import (samples, plans, rarity_transform, allocate, quota,
                              SEED, OUT, RF_KWARGS, RandomForestRegressor)
import math
import argparse
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor

def inputs():
    global splits, y, cells
    d = samples()[2]
    cells = [np.asarray(index) for index in
             d.groupby(['programTitle','planned_trl_gain']).indices.values()
             if d.iloc[index].trl_goal_attainment.nunique()>1]
    y = d.trl_goal_attainment.to_numpy()
    splits = []
    for mode,j,tr,te in plans(d):
        if mode!='random' or j>5:
            break
        train = d.iloc[tr]
        splits.append((tr,te,rarity_transform(train,train).to_numpy(),
                       rarity_transform(train,d.iloc[te]).to_numpy(),
                       d.iloc[te].programTitle.to_numpy()))

def draw(i):
    rng = np.random.default_rng(SEED+50000+i)
    target = y.copy()
    if i:
        for index in cells:
            target[index] = rng.permutation(y[index])
    pooled, proportional = [], []
    for fold,(tr,te,x,z,groups) in enumerate(splits):
        fit = RandomForestRegressor(**RF_KWARGS,random_state=SEED+20000+fold)
        pred = fit.fit(x,target[tr]).predict(z)
        k = math.ceil(.2*len(te))
        yc = target[te] - target[te].mean()
        pooled.append(allocate(pred,k) @ yc/k)
        proportional.append(quota(pred,groups,k) @ yc/k)
    return dict(draw=i,pooled=np.mean(pooled),proportional=np.mean(proportional))

def run(workers=4, draws=999):
    OUT.mkdir(parents=True,exist_ok=True)
    inputs()
    print(len(cells),sum(map(len,cells)),flush=True)
    rows=[]
    with ProcessPoolExecutor(max_workers=workers,initializer=inputs) as pool:
        for i,row in enumerate(pool.map(draw,range(draws+1),chunksize=3)):
            if i%100==0:
                print(i,row,flush=True)
            rows.append(row)
    data = pd.DataFrame(rows)
    data.to_csv(OUT/'blocked_draws.csv',index=False)
    summary=[]
    for metric in ['pooled','proportional']:
        obs = data[metric].iloc[0]
        null = data[metric].iloc[1:]
        count = int((null>=obs-1e-12).sum())
        summary.append(dict(metric=metric,observed=obs,null_mean=null.mean(),
            p025=null.quantile(.025),p975=null.quantile(.975),exceedances=count,
            draws=draws, upper_tail=(count+1)/(draws+1)))
    print(pd.DataFrame(summary).to_string(index=False),flush=True)
    pd.DataFrame(summary).to_csv(OUT/'blocked_summary.csv',index=False)

if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=4)
    run(parser.parse_args().workers)
