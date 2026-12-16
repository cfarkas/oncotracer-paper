import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'lib'))
from ffpe_cna_map import encode_events,burden,jaccard_distance,embed

def event(state,start,end,chrom='1'):return dict(state=state,start=str(start),end=str(end),chrom=chrom)
class FFPEMapTests(unittest.TestCase):
 def test_overlap_and_inclusive_coordinates_not_double_counted(self):
  x=encode_events([event('gain',1,10),event('gain',5,20)]);self.assertEqual(burden(x),20)
 def test_loss_and_gain_are_different_features(self):
  a=encode_events([event('gain',1,10)]);b=encode_events([event('loss',1,10)])
  self.assertEqual(jaccard_distance(a,a),0);self.assertEqual(jaccard_distance(a,b),1)
 def test_exact_base_overlap(self):
  a=encode_events([event('gain',1,10)]);b=encode_events([event('gain',6,15)])
  self.assertAlmostEqual(jaccard_distance(a,b),1-5/15)
 def test_chromosomes_not_confused(self):
  a=encode_events([event('gain',1,10,'1')]);b=encode_events([event('gain',1,10,'2')]);self.assertEqual(jaccard_distance(a,b),1)
 def test_empty_calls_are_not_imputed_events(self):
  self.assertEqual(burden(encode_events([])),0);self.assertEqual(jaccard_distance({},encode_events([event('gain',1,10)])),1)
 def test_amplification_and_deep_loss_preserve_direction(self):
  a=encode_events([event('gain',1,10),event('amplification',5,20)]);self.assertEqual(burden(a),20)
  self.assertEqual(jaccard_distance(encode_events([event('loss',1,10)]),encode_events([event('deep_loss',1,10)])),0)
 def test_invalid_distances_rejected(self):
  with self.assertRaises(ValueError):embed([[0,np.nan],[1,0]],1)
  with self.assertRaises(ValueError):embed([[0,1],[.5,0]],1)
 def test_embedding_preserves_the_input_distances(self):
  x=np.arange(8,dtype=float);d=np.abs(x[:,None]-x[None,:])/7;before=d.copy()
  a,_=embed(d,perplexity=2,seed=2026)
  np.testing.assert_array_equal(d,before)
  b,_=embed(d,perplexity=2,seed=2026)
  np.testing.assert_allclose(a,b)
if __name__=='__main__':unittest.main()
