import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'lib'))
from evaluate_ichor_fallback import support,sensitivity,merge_events

class CoarseCNAEvidenceTests(unittest.TestCase):
 def test_relative_flat_profile_is_not_a_gain_even_if_absolute_fit_is_triploid(self):
  self.assertFalse(support(np.zeros(100),100,1,50000000)['retained'])
 def test_sparse_or_short_region_is_not_rescued(self):
  self.assertFalse(support([.5]*19,20,1,10000000)['retained'])
  self.assertFalse(support([.5]*40,100,1,50000000)['retained'])
 def test_odd_even_disagreement_is_rejected(self):
  self.assertFalse(support([.8,-.1]*25,50,1,25000000)['retained'])
 def test_consistent_broad_region_passes(self):
  result=support(np.linspace(.35,.45,80),80,1,40000000)
  self.assertTrue(result['retained']);self.assertGreater(result['ci_low'],0)
 def test_second_resolution_requires_matching_direction_and_coverage(self):
  positive=[(i*1000000+1,(i+1)*1000000,.4) for i in range(12)]
  negative=[(a,b,-v) for a,b,v in positive]
  self.assertTrue(sensitivity(positive,1,12000000,1)['second_passed'])
  self.assertFalse(sensitivity(negative,1,12000000,1)['second_passed'])
  self.assertFalse(sensitivity(positive[:6],1,12000000,1)['second_passed'])
 def test_only_bookended_same_direction_regions_are_combined(self):
  events=[dict(chrom='1',start=1,end=10000000,state='gain'),dict(chrom='1',start=10000001,end=20000000,state='gain'),dict(chrom='1',start=20000001,end=30000000,state='loss')]
  bins={'chr1':[(1,10000000,.3),(10000001,20000000,.4),(20000001,30000000,-.4)]}
  result=merge_events(events,bins)
  self.assertEqual(len(result),2);self.assertEqual(result[0]['native_segments'],2);self.assertEqual(result[0]['size_mb'],20)
if __name__=='__main__':unittest.main()
