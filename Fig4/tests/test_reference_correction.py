import sys, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'blood_menet/scripts'))
import reference_correction_model as model


def reference():
    rng=np.random.default_rng(7);A=rng.uniform(.05,.95,(160,3))
    return dict(A=A,D=A.copy(),supported=np.ones(3,bool),variance=np.full(160,.01),
                gap=np.full(160,.3),prototype_class=np.arange(3))


class CorrectionTests(unittest.TestCase):
    def test_known_mixture_and_erythroid_retained(self):
        s=reference();truth=np.array([.2,.3,.5]);p,d=model.fit(s,s['A']@truth,np.full(160,5))
        np.testing.assert_allclose(p,truth,atol=1e-4)
        self.assertLess(d['kkt_residual'],2e-5)

    def test_duplicate_prototype_does_not_duplicate_class_mass(self):
        s=reference();truth=np.array([.2,.3,.5]);s['D']=np.column_stack([s['A'],s['A'][:,1]])
        s['prototype_class']=np.array([0,1,2,1]);p,_=model.fit(s,s['A']@truth,np.full(160,5))
        np.testing.assert_allclose(p,truth,atol=1e-4)

    def test_missing_observations_are_not_zero_methylation(self):
        s=reference();truth=np.array([.2,.3,.5]);x=s['A']@truth;n=np.full(160,5);n[:60]=0;x[:60]=1000
        p,d=model.fit(s,x,n);np.testing.assert_allclose(p,truth,atol=1e-4);self.assertEqual(d['regions'],100)

    def test_insufficient_coverage_is_missing(self):
        s=reference();p,d=model.fit(s,np.zeros(160),np.zeros(160))
        self.assertTrue(np.isnan(p).all());self.assertEqual(d['reason'],'insufficient_observed_evidence')

    def test_no_class_is_forced_into_absent_mixture(self):
        s=reference();truth=np.array([.4,.6,0]);p,_=model.fit(s,s['A']@truth,np.full(160,10))
        self.assertLess(p[-1],1e-4)

    def test_hierarchy_conserves_mass_and_leaves_unknowns(self):
        rows=model.hierarchical_display(np.array([.7,.3]),np.array([.4,.3,.3]),['B','T'],['B1','B2','T1'],
            {'B1':'B','B2':'B','T1':'T'},{'B1':True,'B2':False,'T1':False},{'B1':.05})
        self.assertAlmostEqual(sum(r['fraction'] for r in rows),1)
        self.assertAlmostEqual(sum(r['fraction'] for r in rows if r['parent']=='B'),.7)
        self.assertAlmostEqual(next(r['fraction'] for r in rows if r['cell_type']=='B: unresolved subtype'),.3)

    def test_no_negative_controls_is_not_detection_evidence(self):
        self.assertEqual(model.negative_threshold([]),1.)
        self.assertGreaterEqual(model.negative_threshold(np.zeros(40)),.05)

    def test_unknown_parent_is_not_zero(self):
        rows=model.hierarchical_display(np.array([np.nan]),np.array([.8]),['B'],['B1'],{'B1':'B'}, {'B1':True},{'B1':.05})
        self.assertTrue(np.isnan(rows[-1]['fraction']))

if __name__=='__main__':unittest.main()
