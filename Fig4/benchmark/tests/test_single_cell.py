"""Scientific checks for reference-only selection and region/native-call alignment."""
import tempfile,unittest,sys,json
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts'))
import single_cell_reference_utils as reference
import benchmark_single_cell_methylomes as adapter
class ReferenceTests(unittest.TestCase):
 def test_heldout_donor_is_separate_for_all_labels(self):
  records=[dict(cell_type=c,donor=d) for c in ['B','T'] for d in ['D1','D2'] for _ in range(8)]
  train,test,mode=reference.split_cells(records)
  self.assertEqual(set(train)&set(test),set());self.assertEqual(set(train)|set(test),set(range(len(records))))
  self.assertTrue(set(records[i]['donor'] for i in train).isdisjoint(records[i]['donor'] for i in test))
  self.assertEqual({records[i]['cell_type'] for i in train},{'B','T'})
 def test_missing_reference_marker_is_never_zero_filled(self):
  A=np.tile([.1,.9],(100,1));A[0,1]=np.nan
  selected,qc=reference.select_markers(A)
  self.assertNotIn(0,selected);self.assertEqual(len(selected),99)
 def test_single_donor_cannot_claim_donor_holdout(self):
  records=[dict(cell_type=c,donor='one') for c in ['B','T'] for _ in range(20)]
  train,test,mode=reference.split_cells(records)
  self.assertIn('not_donor_generalization',mode);self.assertEqual(len(test),8)
 def test_regions_use_each_interior_cpg_once(self):
  previous=adapter.BASE
  try:
   with tempfile.TemporaryDirectory() as d:
    root=Path(d);(root/'inputs').mkdir();(root/'cache/S').mkdir(parents=True)
    (root/'inputs/array_markers.bed').write_text(''.join(f'chr1\t{p}\t{p+2}\n' for p in [10,12,14,20,22]))
    np.savez(root/'cache/S/array_calls.npz',cpg_idx=np.arange(5),read_idx=np.arange(5),flags=np.full(5,12,dtype=np.uint8))
    (root/'cache/S/array_extraction.json').write_text('{}')
    atlas=root/'atlas.tsv';atlas.write_text('marker_id\tchrom\tstart\tend\tregion_start\tregion_end\tB\tT\nr\tchr1\t12\t14\t10\t22\t0.1\t0.9\n')
    adapter.BASE=root;calls,source=adapter.source_evidence({'sample':'S'},{'path':str(atlas)})
    self.assertEqual(list(calls['read_idx']),[1,2,3]);self.assertEqual(calls['n80'].sum(),3)
    # A repeated interval must fail rather than silently double count.
    with atlas.open('a') as f:f.write('r2\tchr1\t14\t16\t12\t22\t0.2\t0.8\n')
    with self.assertRaises(ValueError):adapter.source_evidence({'sample':'S'},{'path':str(atlas)})
  finally:adapter.BASE=previous
if __name__=='__main__':unittest.main()
