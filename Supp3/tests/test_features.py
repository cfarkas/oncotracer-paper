"""Independent examples for methylation aggregation and molecule resampling."""
import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from support import flags,cpg_counts,feature_vector,informative_reads

class Features(unittest.TestCase):
 def fixture(self):
  # One methylated call at CpG0 and three unmethylated calls at CpG1.
  # A fourth molecule has a CpG in another feature; CpG3 is pan39-only.
  return dict(read_idx=np.array([0,0,1,2,3,4]),cpg_idx=np.array([0,1,1,1,2,3]),
   flags=np.array([flags(x) for x in [1.,0.,0.,0.,1.,0.]],dtype=np.uint8),
   cpg_feature=np.array([0,0,1,-1]),cpg_pan39=np.array([0,0,-1,1]))
 def test_native_cpg_mean_differs_from_count_pooling(self):
  z=self.fixture();mean,meta=feature_vector(z,3);pooled,_=feature_vector(z,3,weighted=True)
  np.testing.assert_allclose(mean[:2],[.5,1.]);np.testing.assert_allclose(pooled[:2],[.25,1.])
  self.assertTrue(np.isnan(mean[2]));self.assertEqual(meta['confident_CpG_calls'],5)
 def test_absent_feature_remains_missing(self):
  z=self.fixture();x,meta=feature_vector(z,3,weights=np.zeros(5))
  self.assertTrue(np.isnan(x).all());self.assertEqual(meta['covered_regions'],0)
 def test_resampling_keeps_cpgs_on_same_molecule(self):
  z=self.fixture();m,n=cpg_counts(z,weights=np.array([2,0,0,0,0]))
  np.testing.assert_array_equal(m,[2,0,0,0]);np.testing.assert_array_equal(n,[2,2,0,0])
  x,_=feature_vector(z,3,weights=np.array([2,0,0,0,0]));self.assertEqual(x[0],.5);self.assertTrue(np.isnan(x[1]))
 def test_pan_only_reads_not_used_as_menet_evidence(self):
  z=self.fixture();np.testing.assert_array_equal(informative_reads(z),[0,1,2,3]);np.testing.assert_array_equal(informative_reads(z,model='pan39'),[0,1,2,4])
 def test_thresholds_monotone_on_native_probability_grid(self):
  for p in (np.arange(512)+.5)/512:
   f=flags(float(p));ns=[(f>>s)&1 for s in [0,2,4]];ms=[(f>>(s+1))&1 for s in [0,2,4]]
   self.assertGreaterEqual(ns[0],ns[1]);self.assertGreaterEqual(ns[1],ns[2]);self.assertTrue(all(m<=n for m,n in zip(ms,ns)))
 def test_confidence_filter_removes_ambiguous_calls(self):
  z=self.fixture();z['flags'][0]=flags(.75)
  x70,_=feature_vector(z,3,70);x80,_=feature_vector(z,3,80)
  self.assertEqual(x70[0],.5);self.assertEqual(x80[0],0.)

if __name__=='__main__':unittest.main()
