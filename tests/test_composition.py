import itertools
from pathlib import Path
import sys
import unittest
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from audit_shortlists import samples, plans, quota, allocate, components, policies, OUT, SEED

class TestComposition(unittest.TestCase):
    def test_fractional_bound_by_enumeration(self):
        y = np.array([3., 1., 5., 1., 2.])
        g = np.array([0,0,0,1,1])
        # Five equal subslots per project; programme masses 1.2 and 0.8.
        feasible = [np.array(a)/5 for a in itertools.product(range(6),repeat=5)
                    if sum(a[:3])==6 and sum(a[3:])==4]
        b = quota(y,g,2)
        self.assertAlmostEqual(b@y,max(a@y for a in feasible))
        self.assertAlmostEqual(components(y,g,b)[1],0.)
        np.testing.assert_allclose(quota(np.ones(5),g,2),np.full(5,.4))

    def test_empty_selected_stratum_and_tie(self):
        y = np.array([.9,.7,.2,.2])
        g = np.array([0,0,1,1])
        a = allocate(np.array([1.,1.,0.,0.]),1)
        np.testing.assert_allclose(a,[.5,.5,0,0])
        np.testing.assert_allclose(components(y,g,a),[.3,.3,0],atol=1e-14)
        self.assertAlmostEqual(components(y,g,np.array([1.,0.,0.,0.]))[2],.1)

    def test_temporal_and_group_separation(self):
        data = samples()[2]
        seen = set()
        for mode,fold,tr,te in plans(data):
            self.assertFalse(set(tr)&set(te))
            if mode=='rolling':
                self.assertLess(data.iloc[tr].endDate.max(),data.iloc[te].startDate.min())
                self.assertFalse(seen.intersection(te))
                seen.update(te)
            if mode=='grouped':
                self.assertFalse(set(data.iloc[tr].programTitle)&set(data.iloc[te].programTitle))

    def test_candidate_outcomes_irrelevant_to_scores(self):
        data = samples()[2]
        _,_,tr,te = next(plans(data))
        train, test = data.iloc[tr].reset_index(drop=True), data.iloc[te].copy()
        a = policies(train,test,'trl_goal_attainment','random',SEED)[0]
        for col in ['current_trl','remaining_trl_gap','trlEnd','realized_trl_progress',
                    'reached','trl_goal_attainment']:
            test[col] = np.nan
        b = policies(train,test,'trl_goal_attainment','random',SEED)[0]
        for name,val in a.items():
            np.testing.assert_allclose(val,b[name])

    def test_reference_tables_if_generated(self):
        if not (OUT/'folds.csv').exists():
            self.skipTest("Run audit_shortlists.py first for output checks.")
        f = pd.read_csv(OUT/'folds.csv')
        self.assertEqual(len(f),4284)
        np.testing.assert_allclose(f.lift,f.mix+f.within,atol=1e-10)
        self.assertTrue((f.proportional<=f.ceiling+1e-10).all())
        self.assertTrue((f.lift<=f.max_lift+1e-10).all())
        p = f.query("rule=='programme_mean'")
        self.assertTrue((p.within.abs()<1e-10).all())
        self.assertTrue((p.proportional.abs()<1e-10).all())
        if (OUT/'blocked_summary.csv').exists():
            check = pd.read_csv(OUT/'blocked_summary.csv')
            first = f.query("design=='random' and fold<=5 and outcome=='attainment' and q==.2 and rule=='forest'")
            np.testing.assert_allclose(check.observed,[first.lift.mean(),first.proportional.mean()])

