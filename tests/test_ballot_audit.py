"""Cross-check constrained paths and ballot bounds without the two archives."""
from pathlib import Path
import sys
import unittest
from itertools import combinations, permutations
import numpy as np
from scipy.sparse import csr_matrix
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from ballot_audit import ranked_path, means, penalty, evaluate, case


class BallotAudit(unittest.TestCase):
    def test_quota_path_against_all_subsets(self):
        rng=np.random.default_rng(140)
        for _ in range(60):
            g=np.repeat(np.arange(3),[3,3,3])
            ids=rng.permutation(9)
            score=rng.integers(0,6,9)
            q=np.array([2,1,1])
            f=np.minimum(q,rng.integers(0,3,3))
            base,add,drop=ranked_path(score,g,q,ids,f)
            actual=means(base,add,drop,score)
            all_values=np.full(5,-np.inf)
            for x in combinations(range(9),4):
                counts=np.bincount(g[list(x)],minlength=3)
                if (counts>=f).all():
                    b=np.maximum(counts-q,0).sum()
                    all_values[b:]=np.maximum(all_values[b:],score[list(x)].mean())
            np.testing.assert_allclose(np.pad(actual,(0,5-len(actual)),mode='edge'),all_values)

    def test_weighted_paired_quadratics(self):
        rng=np.random.default_rng(19)
        g=np.repeat(np.arange(3),[8,6,4])
        weights=np.array([.4,.7,1])
        samples=[(csr_matrix(rng.integers(0,2,(30,L))),csr_matrix(rng.integers(0,2,(70,L))))
                 for L in (8,6,4)]
        n,m=np.array([180,170,190]),np.full(3,70)
        add,drop=np.array([9,15,12,16,13]),np.array([2,5,8,7,0])
        r,lower=penalty(add,drop,g,m,n,6,samples,weights)
        for b in range(5):
            sign=np.zeros(len(g))
            sign[add[b:]],sign[drop[b:]]=1,-1
            q0=qv=big=0.
            for h,(p,v) in enumerate(samples):
                z=sign[g==h]
                a=weights[h]*n[h]/(6*m[h]*(n[h]-m[h]))
                q0+=a*a*m[h]*np.var(p@z)
                qv+=a*a*np.sum((v@z-np.mean(p@z))**2)
                big=max(big,a*abs(z).sum())
            for delta,value in [(.025/5,r[b])]+([(.025,lower)] if b==0 else []):
                t=np.log(1/delta)
                lam=min(.8/big,1/(big+np.sqrt(q0/(2*t))))
                self.assertAlmostEqual(t/lam+lam*qv/(2*(1-lam*big)),value)
        self.assertEqual(r[-1],0)

    def test_without_replacement_identity(self):
        x=np.array([-2.,-1.,0.,1.,3.,5.])
        for perm in permutations(x):
            n,m=len(perm),4
            gap=np.mean(perm[m:])-np.mean(perm[:m])
            calculated=sum(n*(np.mean(perm[j:])-perm[j])/(m*(n-j-1)) for j in range(m))
            self.assertAlmostEqual(gap,calculated)

    def test_proposal_does_not_read_test(self):
        rng=np.random.default_rng(18)
        g=np.repeat([0,1],4)
        samples=[(csr_matrix(rng.random((60,4))<p),csr_matrix(rng.random((100,4))<p))
                 for p in (.8,.25)]
        pilot,val=[np.concatenate([x[i].mean(axis=0).A1 for x in samples]) for i in [0,1]]
        def res(y):
            c=evaluate(np.arange(8),g,np.array([2,2]),pilot,val,y,np.array([220,200]),
                       np.array([100,100]),samples)
            row=case(c,.1)
            return tuple(row[k] for k in ('certified','eligible','naive','empirical'))
        self.assertEqual(res(pilot),res(1-pilot))

