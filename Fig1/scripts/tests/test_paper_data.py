import sys,tempfile,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'lib'))
from paper_data import profile_from_bed,weighted_median,union_bp,pathology_family
class DataTests(unittest.TestCase):
 def test_weighted_values_do_not_overweight_short_refined_bins(self):
  self.assertEqual(weighted_median([-.5,.5],[100,900]),.5)
 def profile(self,content):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'bins.bed';p.write_text(content)
   return profile_from_bed(p,[{'chrom':'1','start_0based':0,'end_0based':1000000}],{'1':0})
 def test_missing_window_not_filled(self):
  x=self.profile('chr1\t0\t400000\tx\t0.3\t.\n');self.assertTrue(np.isnan(x[0]))
 def test_half_observed_window_is_eligible(self):
  x=self.profile('chr1\t0\t500000\tx\t0.3\t.\n');self.assertAlmostEqual(x[0],.3)
 def test_overlap_rejected(self):
  with self.assertRaises(ValueError):self.profile('chr1\t0\t750000\tx\t0.3\t.\nchr1\t500000\t1000000\tx\t0.2\t.\n')
 def test_union_uses_inclusive_event_coordinates(self):
  self.assertEqual(union_bp([{'chrom':'1','start':'1','end':'10'},{'chrom':'1','start':'5','end':'20'},{'chrom':'2','start':'1','end':'1'}]),21)
 def test_non_hodgkin_not_misgrouped_as_hodgkin(self):
  self.assertEqual(pathology_family('Follicular lymphoma / small B-cell non-Hodgkin lymphoma'),'Follicular / small B-cell lymphoma')
 def test_uncertain_dlbcl_family_is_not_inferred_from_classifier(self):
  self.assertEqual(pathology_family('Diffuse large B-cell lymphoma (probable), germinal-center phenotype'),'Large B-cell lymphoma')
if __name__=='__main__':unittest.main()
