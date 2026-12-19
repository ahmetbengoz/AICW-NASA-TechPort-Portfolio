"""Direct enumeration of both allocation and adverse scenarios on small instances."""
import unittest
from pathlib import Path
import itertools as it
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from transfer_limits import distance, path, robust, first, deficit_floor


def choices(n,k):
    return [np.isin(np.arange(n),c) for c in it.combinations(range(n),k)]


def enumerate_scores(y,lo,hi,g,a,r,gamma):
    k=int(a.sum())
    scenarios=[]
    for changed in it.combinations(range(len(y)),gamma):
        for ends in it.product((0,1),repeat=gamma):
            z=y.copy()
            for idx,side in zip(changed,ends):
                z[idx]=(lo,hi)[side][idx]
            scenarios.append(z)
    alts=choices(len(y),k)
    val=(np.array(scenarios)@(np.vstack(alts)*1.-r).T).min(axis=0)
    # Independent edit count by L1 norm of counts.
    b=np.array([np.abs(np.bincount(g[x],minlength=3)-np.bincount(g[a],minlength=3)).sum()//2
                for x in alts])
    return np.array([val[b<=i].max() for i in range(k+1)]),alts,val


class TransferTests(unittest.TestCase):
    def test_compare_to_full_enumeration(self):
        rng=np.random.default_rng(42)
        for rep in range(32):
            n,k=7,3
            a,r=[rng.permutation(n)<k for _ in range(2)]
            g=rng.integers(3,size=n)
            y=rng.integers(0,7,size=n)/6
            if rep%2:
                y[r]=1
            lo=np.maximum(y-rng.random(n),0)
            hi=np.minimum(y+rng.random(n),1)
            for gam in (0,1,2,6):
                exact,alts,values=enumerate_scores(y,lo,hi,g,a,r,gam)
                result,witness=robust(y,lo,hi,g,a,r,np.arange(n),gam)
                np.testing.assert_allclose(result,exact,atol=1.e-10)
                for j,x in enumerate(witness):
                    self.assertLessEqual(distance(x,a,g),j)
                    self.assertAlmostEqual(values[next(i for i,v in enumerate(alts) if np.array_equal(x,v))],
                                           exact[j])
                D=deficit_floor(y,lo,g,a,r,gam)
                self.assertTrue(np.all(exact>=-D-1.e-9))
                self.assertTrue(np.all(exact<=k-r@y-D+1.e-9))
                if (y[r]==1).all():
                    np.testing.assert_allclose(exact,-D,atol=1.e-10)
                    if gam:
                        self.assertEqual(first(exact),distance(r,a,g))

    def test_plateau_followed_by_gain(self):
        y=np.ones(4)
        g=np.array([0,0,1,1])
        a=g==0
        r=g==1
        z,_=robust(y,0*y,y,g,a,r,np.arange(4),1)
        np.testing.assert_allclose(z,[-1.,-1.,0.])

    def test_shared_adjustment_cancels(self):
        y=np.array([.5,.9,.4])
        a=np.array([True,True,False])
        z,_=robust(y,np.zeros(3),np.ones(3),np.arange(3),a,a,np.arange(3),2)
        self.assertAlmostEqual(z[0],0.)




class TiedQuotaTests(unittest.TestCase):
    def test_match_all_integer_compositions(self):
        from mobility_ties import counts
        rng=np.random.default_rng(609)
        for rep in range(75):
            m=4
            lower=rng.integers(0,3,size=m)
            upper=lower+rng.integers(0,4,size=m)
            k=rng.integers(max(1,lower.sum()),upper.sum()+1)
            a=rng.multinomial(k,np.full(m,1./m))
            values=[int(np.abs(a-q).sum()//2) for q in it.product(
                *[range(l,h+1) for l,h in zip(lower,upper)]) if sum(q)==k]
            self.assertEqual(counts(lower,upper,a,k),(min(values),max(values)))


if __name__=='__main__':
    unittest.main()
