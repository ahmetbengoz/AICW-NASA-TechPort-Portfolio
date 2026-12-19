"""Audit integer review lists and worst-case losses with shared outcome corrections."""
import numpy as np


def chosen(score, k, ids):
    z = np.zeros(len(score), dtype=bool)
    z[np.lexsort((np.asarray(ids), -np.asarray(score)))[:k]] = True
    return z


def distance(a, b, groups):
    return sum(max(0, int(a[groups == g].sum()) - int(b[groups == g].sum()))
               for g in np.unique(groups))


def path(v, groups, anchor, ids):
    """One best list per at-most budget. Break ties by ID, never by outcome."""
    k = int(anchor.sum())
    z = np.zeros(len(v), dtype=bool)
    for h in np.unique(groups):
        cell = groups == h
        z[cell] = chosen(v[cell], int(anchor[cell].sum()), ids[cell])
    j = np.lexsort((ids, -v))
    add, drop = j[~z[j]], j[z[j]][::-1]
    result = np.tile(z, (k + 1, 1))
    for step, (i, l) in enumerate(zip(add, drop), 1):
        if v[i] <= v[l]:
            break
        result[step:, i], result[step:, l] = True, False
    return result


def robust(y, lo, hi, groups, anchor, ref, ids, gamma):
    """Best guaranteed *total difference* to a frozen reference, and witnesses.

    Up to gamma projects can be corrected to any point of the given intervals.
    Only projects in the symmetric difference have nonzero exposure.
    """
    if not (np.all(lo <= y) and np.all(y <= hi) and int(gamma) == gamma and gamma >= 0):
        raise ValueError('invalid bounds or budget')
    k = int(anchor.sum())
    assert k == ref.sum() and k > 0
    d = np.where(ref, hi-y, y-lo)
    thresholds = np.unique(np.r_[0., d]) if gamma < 2*k else [0.]
    values = np.full(k+1, -np.inf)
    winners = np.zeros((k+1, len(y)), dtype=bool)
    for t in thresholds:
        excess = np.maximum(0., d-t)
        v = y + np.where(ref, excess, -excess)
        lists = path(v, groups, anchor, ids)
        scores = lists @ v - ref @ v - gamma*t
        update = scores > values
        winners[update] = lists[update]
        values[update] = scores[update]
    return values, winners


def first(values):
    return int(np.flatnonzero(values >= -1e-10)[0])


def deficit_floor(y,lo,groups,anchor,ref,gamma):
    """Minimum worst deficit of mandatory non-reference projects (total, not mean).
    Exact gap to a perfect reference; otherwise subtract its nominal deficit for a bound.
    """
    k=int(ref.sum())
    best=np.full(k+1,np.inf)
    drop=y-lo
    surpluses=[]
    for h in np.unique(groups):
        cell=groups==h
        count=int(anchor[cell].sum())-int(ref[cell].sum())
        if count>0:
            surpluses.append((cell & ~ref,count))
    for t in np.unique(np.r_[0.,drop[~ref]]):
        costs=1-y+np.maximum(0.,drop-t)
        selected=[]
        for mask,count in surpluses:
            selected.extend(np.sort(costs[mask])[:count])
        prefix=np.r_[0.,np.cumsum(sorted(selected))]
        val=gamma*t+prefix[np.maximum(0,len(selected)-np.arange(k+1))]
        best=np.minimum(best,val)
    return best

