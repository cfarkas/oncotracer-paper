"""Scientific checks for nested reference-based NNLS refinement."""
import importlib.util
from pathlib import Path
import unittest
import numpy as np
p=Path(__file__).resolve().parents[1]/"blood_menet/scripts/nnls_refit_model.py"
spec=importlib.util.spec_from_file_location("tested_nnls_refit",p)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

class ReferenceFitChecks(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(823)
        self.A=rng.uniform(.05,.95,(160,3))
        self.stats=dict(A=self.A,median=self.A.copy(),supported=np.ones(3,bool),
                        variance=np.linspace(.001,.1,160),reliability=np.ones(160))
        self.n=np.full(160,4)

    def test_exact_mixture_all_recipes(self):
        truth=np.array([.2,.0,.8]);x=self.A@truth
        for recipe in m.RECIPES:
            pred,_,_=m.fit(self.stats,x,self.n,recipe)
            self.assertIsNotNone(pred,recipe)
            np.testing.assert_allclose(pred,truth,atol=2e-5,err_msg=recipe)
            self.assertGreaterEqual(pred.min(),0)
            self.assertAlmostEqual(pred.sum(),1,places=10)

    def test_true_constraint_differs_from_posthoc_normalization(self):
        x=LocalContactc6196780dc96db6a([.2,.3,.5])+.09
        unconstrained,_,_=m.fit(self.stats,x,self.n,"refit_NNLS")
        constrained,_,_=m.fit(self.stats,x,self.n,"refit_simplex")
        self.assertFalse(np.allclose(unconstrained,constrained,atol=1e-4))
        self.assertLessEqual(np.mean((self.A@constrained-x)**2),np.mean((self.A@unconstrained-x)**2)+1e-10)

    def test_no_estimate_without_observed_evidence(self):
        for recipe in m.RECIPES:
            pred,regions,sites=m.fit(self.stats,np.full(160,np.nan),np.zeros(160),recipe)
            self.assertIsNone(pred);self.assertEqual((regions,sites),(0,0))

    def test_heldout_values_do_not_change_signatures_or_reliability(self):
        rng=np.random.default_rng(51)
        ref=dict(beta=rng.uniform(0,1,(9,160)),study=np.array(["A","A","B"]*3))
        labels=np.array(["a"]*3+["b"]*3+["c"]*3);groups=np.array([0,1,3,4,6,7]);ix=np.arange(160)
        before=m.reference_statistics(ref,labels,["a","b","c"],groups,ix)
        ref["beta"][[2,5,8]]=1-ref["beta"][[2,5,8]]
        after=m.reference_statistics(ref,labels,["a","b","c"],groups,ix)
        for k in before:np.testing.assert_allclose(before[k],after[k],equal_nan=True)

    def test_study_balance_and_missingness_preserved(self):
        beta=np.r_[np.full((10,160),.2),np.full((1,160),.8)]
        beta[:,0]=np.nan
        ref=dict(beta=beta,study=np.array(["large"]*10+["small"]))
        stats=m.reference_statistics(ref,np.array(["a"]*11),["a"],np.arange(11),np.arange(160))
        np.testing.assert_allclose(stats["A"][1:,0],.5)
        self.assertTrue(np.isnan(stats["A"][0,0]))
        self.assertTrue(np.isnan(stats["median"][0,0]))

if __name__=="__main__":unittest.main()
