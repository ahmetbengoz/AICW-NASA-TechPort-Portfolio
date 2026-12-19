#!/usr/bin/env python3
"""Cohort-level audits for technology screening. Inputs are the frozen v3 data.

Recreate all scientific exhibits with python scripts/reproduce_composition.py.
All candidate outcomes enter the evaluation only after policy construction.
"""
import os
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_var] = "1"
from concurrent.futures import ProcessPoolExecutor
import math
import argparse
import hashlib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold, RepeatedKFold
from run_validation_extension import (ROOT, FEATURES, SEED, RF_KWARGS,
    rarity_transform, training_normalize, learned_profile, objective_profiles,
    prepare_data, waspas_scores)

RAW = ROOT / 'data/raw/techport_projects_batch1.csv'
EXPECTED = '904795730b4dd9df8a5d7e804729835ef852c646dae85fe85e66aab79e983d90'
OUT = ROOT / 'outputs' / 'composition'
ENDPOINTS = {'progress': 'realized_trl_progress', 'attainment': 'trl_goal_attainment',
             'reached': 'reached'}
FRACTIONS = (0.10, 0.20, 0.30)


def samples():
    assert hashlib.sha256(RAW.read_bytes()).hexdigest() == EXPECTED
    raw, primary, common = prepare_data(RAW)
    common = common.reset_index(drop=True)
    assert raw.projectId.is_unique and common.programTitle.notna().all()
    assert (common.realized_trl_progress <= common.planned_trl_gain).all()
    common['reached'] = (common.current_trl >= common.trlEnd).astype(float)
    return raw, primary, common


def plans(d):
    random = RepeatedKFold(n_splits=5, n_repeats=5, random_state=SEED)
    for i, (tr, te) in enumerate(random.split(d)):
        yield 'random', i+1, tr, te
    # Greedy balancing by group size, without shuffling.
    for i, (tr, te) in enumerate(GroupKFold(5).split(d, groups=d.programTitle)):
        yield 'grouped', i+1, tr, te
    for year in (2016, 2018, 2020, 2022):
        cut = pd.Timestamp(year, 10, 1)
        test = (d.startDate >= cut) & (d.startDate < cut + pd.DateOffset(years=2))
        yield 'rolling', year, np.flatnonzero(d.endDate < cut), np.flatnonzero(test)


def allocate(score, slots):
    """Expected top mass at a possibly noninteger capacity, splitting exact ties."""
    if not (0 < slots <= len(score)) or not np.isfinite(score).all():
        raise ValueError('infeasible capacity or invalid scores')
    boundary = np.sort(score)[-math.ceil(slots)]
    a = (score > boundary).astype(float)
    tied = score == boundary
    a[tied] = (slots - a.sum()) / tied.sum()
    return a


def quota(score, groups, k):
    a = np.zeros(len(score))
    for group in np.unique(groups):
        idx = groups == group
        a[idx] = allocate(score[idx], k * int(idx.sum()) / len(score))
    return a


def components(y, groups, a):
    """Exact candidate-reference decomposition; no division by selected group size."""
    means = np.empty_like(y, dtype=float)
    for group in np.unique(groups):
        idx = groups == group
        means[idx] = y[idx].mean()
    q = a / a.sum()
    return q @ y - y.mean(), q @ means - y.mean(), q @ (y - means)


def policies(train, test, outcome, mode, seed):
    feature_only = test.drop(columns=list(ENDPOINTS.values()) +
                              ['current_trl','remaining_trl_gap','trlEnd'])
    x, z = rarity_transform(train, train), rarity_transform(train, feature_only)
    y = train[outcome].to_numpy()
    raw, w, fallback = learned_profile(train, outcome, mode, seed)
    normal = training_normalize(x, z)
    profiles = objective_profiles(x)
    forest = RandomForestRegressor(**RF_KWARGS, random_state=seed).fit(x, y)
    hgb = HistGradientBoostingRegressor(min_samples_leaf=10, max_leaf_nodes=15,
        learning_rate=.05, max_iter=150, l2_regularization=.1, random_state=seed).fit(x, y)
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.)).fit(x, y)
    # Training ranks supply empirical orientation, not normative preferences.
    corr = x.corrwith(pd.Series(y, index=x.index), method='spearman').fillna(0).to_numpy()
    u = (z - x.min()).div((x.max()-x.min()).replace(0, 1)).to_numpy()
    prior = np.array([1,-1,1,1,1,1])
    oriented = lambda signs: np.where(signs < 0, 1-u, u) @ w
    prog_mean = train.groupby('programTitle')[outcome].mean()
    scores = {'gain': z.planned_trl_gain.to_numpy(),
              'programme_mean': feature_only.programTitle.map(prog_mean).fillna(y.mean()).to_numpy(),
              'equal': normal @ profiles['Equal'], 'critic': normal @ profiles['CRITIC'],
              'entropy': normal @ profiles['Entropy'],
              'additive': normal @ w, 'waspas': waspas_scores(normal, w),
              'range_fixed': oriented(prior), 'range_signed': oriented(np.where(corr<0,-1,1)),
              'impurity': normal @ forest.feature_importances_,
              'ridge': ridge.predict(z), 'forest': forest.predict(z), 'boost': hgb.predict(z)}
    # Drop duration, organisation count and estimated gain simultaneously.
    minimal = ['initial_trl','taxonomy_level','taxonomy_rarity']
    scores['minimal'] = RandomForestRegressor(**RF_KWARGS, random_state=seed).fit(
        x[minimal], y).predict(z[minimal])
    return scores, raw, w, fallback, corr


def evaluate(job):
    name, mode, fold, ti, vi = job
    d = samples()[2]
    train, test = d.iloc[ti].reset_index(drop=True), d.iloc[vi].reset_index(drop=True)
    assert not set(train.projectId) & set(test.projectId)
    if mode == 'grouped':
        assert not set(train.programTitle) & set(test.programTitle)
    if mode == 'rolling':
        assert train.endDate.max() < test.startDate.min()
    meta = dict(outcome=name, design=mode, fold=fold, train_n=len(train), n=len(test))
    seed = SEED + 20000 + (fold-1 if mode == 'random' else (24+fold if mode=='grouped' else fold))
    scores, raw, w, fallback, corr = policies(train, test, ENDPOINTS[name],
        'programme' if mode=='grouped' else mode, seed)
    weights = [dict(**meta, feature=f, importance=a, weight=b, association=c, fallback=fallback)
               for f,a,b,c in zip(FEATURES,raw,w,corr)]
    y = test[ENDPOINTS[name]].to_numpy()
    groups = test.programTitle.to_numpy()
    rows, detail = [], []
    for fraction in FRACTIONS:
        k = math.ceil(fraction*len(test))
        ceiling = quota(y,groups,k) @ y / k - y.mean()
        for rule, score in scores.items():
            a = allocate(score,k)
            b = quota(score,groups,k)
            lift, mix, within = components(y,groups,a)
            balanced = b @ y / k - y.mean()
            assert np.isclose(lift,mix+within) and np.isclose(a.sum(),k)
            assert np.isclose(b.sum(),k) and balanced <= ceiling+1e-10
            assert np.isclose(components(y,groups,b)[1],0)
            rows.append(dict(**meta, q=fraction, k=k, rule=rule, base=y.mean(),
              lift=lift, mix=mix, within=within, proportional=balanced, ceiling=ceiling,
              max_lift=np.sort(y)[-k:].mean()-y.mean()))
            if fraction == .2:
                for pid, val, pred, mass, bal in zip(test.projectId,y,score,a,b):
                    detail.append(dict(**meta, project_id=int(pid), rule=rule, observed=val,
                                       score=pred, pooled=mass, proportional=bal))
    return rows, weights, detail

def run(workers=3):
    OUT.mkdir(parents=True,exist_ok=True)
    raw, d, s = samples()
    jobs = [(name,*item) for item in plans(s) for name in ENDPOINTS]
    pieces = [[],[],[]]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, result in enumerate(pool.map(evaluate,jobs)):
            for coll, vals in zip(pieces,result):
                coll.extend(vals)
            if (i+1)%6 == 0:
                print(i+1, '/', len(jobs),flush=True)
    folds, weights, details = [pd.DataFrame(a) for a in pieces]
    for df, file in zip([folds,weights,details],['folds','weights','allocations']):
        df.to_csv(OUT/(file+'.csv'),index=False,float_format='%.14g')
    metrics = ['lift','mix','within','proportional','ceiling','max_lift']
    summary = folds.groupby(['outcome','design','q','rule'])[metrics].mean().reset_index()
    summary.to_csv(OUT/'summary.csv',index=False,float_format='%.8f')
    print('Completed', len(folds),'cohort-policy-capacity comparisons.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=3)
    run(parser.parse_args().workers)
