"""Independent enumeration and identity checks for the finite pool audit."""
from pathlib import Path
import sys
import itertools as it
import unittest
import numpy as np
from scipy.sparse import csr_matrix
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from panel_audit import ordered, decide, route_audit, ranked_path, freeze, split, radius
from panel_recheck import recount, upper


class PanelTests(unittest.TestCase):
    def test_fresh_check_on_a_frozen_path(self):
        rng = np.random.default_rng(59)
        blocks = [csr_matrix((rng.random((183+i,8))<p).astype(int))
                  for i,p in enumerate([.84,.22,.52])]
        ids = np.arange(24)
        g = np.repeat(np.arange(3),8)
        q = np.array([3,3,3])
        pilot,val,_,n,m,samples = split(blocks,46)
        p,est,next_sample = recount(blocks,46)
        np.testing.assert_array_equal(p,pilot)
        sizes = np.array([x.shape[0] for x in blocks])[g]
        np.testing.assert_allclose(est,((sizes-n[g])*pilot+n[g]*val)/sizes)
        for (x,y),(known,fresh,T),source in zip(samples,next_sample,blocks):
            np.testing.assert_equal(known.toarray(),np.vstack((x.toarray(),y.toarray())))
            self.assertEqual(len(fresh.toarray()),7*T//10-3*T//10)
        a,adds,drops,_,lv,mo = freeze(ids,g,q,pilot,val,n,m,samples,8,None)
        frozen = [(x,y,z.shape[0]) for (x,y),z in zip(samples,blocks)]
        for b,limit in enumerate(lv+radius(mo,.05/3)):
            delta = np.zeros(len(ids))
            delta[adds[b:]] = 1
            delta[drops[b:]] = -1
            self.assertAlmostEqual(upper(delta,frozen,9,8),limit)

    def test_fixed_population_contrast(self):
        for perm in it.permutations([-2.,0.,1.,3.,5.]):
            for m in (1,3,4):
                pilot=np.array([1.,-1.])
                actual=np.mean(np.r_[pilot,perm])
                extrap=(pilot.sum()+len(perm)*np.mean(perm[:m]))/7
                rhs=sum((np.mean(perm[i:])-perm[i])*5*(5-m)/(m*7*(5-i-1)) for i in range(m))
                self.assertAlmostEqual(actual-extrap,rhs)

    def test_paired_estimate(self):
        rng=np.random.default_rng(108)
        blocks=[csr_matrix((rng.random((120+z,8))<p).astype(int)) for z,p in enumerate([.84,.22,.52])]
        ids=np.arange(24)
        g=np.repeat(np.arange(3),8)
        q=np.array([3,3,3])
        pilot,val,_,n,m,samples=split(blocks,9)
        a,adds,drops,_,lv,mo=freeze(ids,g,q,pilot,val,n,m,samples,8,None)
        self.assertGreater(len(adds),1)
        for b in range(len(adds)):
            delta=np.zeros(len(ids))
            delta[adds[b:]]=1
            delta[drops[b:]]=-1
            direct=p=v=M=0.
            for h,(x,y) in enumerate(samples):
                px=x@delta[g==h]
                vy=y@delta[g==h]
                size=len(px)+n[h]
                direct+=(px.sum()+vy.mean()*n[h])/(9*size)
                a0=n[h]/(9*m[h]*size)
                p+=a0*a0*m[h]*px.var()
                v+=a0*a0*((vy-px.mean())**2).sum()
                M=max(M,a0*abs(delta[g==h]).sum())
            self.assertAlmostEqual(lv[b],direct)
            np.testing.assert_allclose([r[b] for r in mo[:3]],[p,v,M])

    def test_ordered_stops_at_reversal(self):
        v=np.array([.03,.016,.005,.017,.007,0.])
        mo=(np.zeros(5),np.zeros(5),np.ones(5)*1e-6,np.ones(5)*1e-10)
        j,c=ordered(v,mo,.01)
        self.assertEqual((j,c),(2,4))
        self.assertEqual([decide(j,c,x) for x in [1,2,3,4]],['exclude','open','open','support'])
        self.assertEqual(decide(0,0,0),'retain')

    def test_repair_cost_vs_all_lists(self):
        rng=np.random.default_rng(216)
        g=np.repeat(np.arange(3),3)
        ids=np.arange(9)
        lists=[np.isin(ids,s) for s in it.combinations(ids,4)]
        counts=lambda z:tuple(np.bincount(g[z],minlength=3))
        for _ in range(50):
            v=rng.random(9)
            x,add,drop=ranked_path(rng.random(9),g,[2,1,1],ids)
            path=[x.copy()]
            for a,d in zip(add,drop):
                z=path[-1].copy()
                z[a],z[d]=True,False
                path.append(z)
            for b,z in enumerate(path):
                gap=lambda t:(v[path[-1]].sum()-v[t].sum())/4
                same=[t for t in lists if counts(t)==counts(z)]
                along=[t for t in lists if counts(t) in [counts(s) for s in path[:b+1]]]
                fixed,swap,anywhere=route_audit(x,add,drop,g,v,b,.02)
                self.assertAlmostEqual(min(map(gap,same)),fixed)
                self.assertAlmostEqual(min(map(gap,along)),anywhere)
                self.assertEqual(swap,min(((t&~z).sum() for t in same if gap(t)<=.02),default=-1))

