import sys,unittest,tempfile,csv,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'lib'))
from fusion_scoring import score_event,write_report
class FusionScoreTests(unittest.TestCase):
 def event(self,split=4,pairs=0,total=None,ambiguous=False,support='split_read_supported_candidate'):
  return dict(split_templates=split,discordant_pair_templates=pairs,unique_templates=split+pairs if total is None else total,ambiguous_gene_assignment=ambiguous,support_class=support)
 def test_four_templates_are_not_strong(self):
  r=score_event(self.event());self.assertEqual(r['score'],80);self.assertFalse(r['strong_candidate']);self.assertTrue(r['good_candidate']);self.assertEqual(r['report_label'],'good_candidate')
 def test_five_unambiguous_split_templates_are_provisionally_strong(self):
  r=score_event(self.event(split=5,ambiguous='False'));self.assertEqual(r['report_label'],'strong_candidate');self.assertTrue(r['strong_candidate'])
 def test_ambiguity_never_becomes_strong_with_more_reads(self):
  r=score_event(self.event(split=100,ambiguous='True'));self.assertEqual(r['score'],25);self.assertFalse(r['strong_candidate']);self.assertFalse(r['good_candidate']);self.assertEqual(r['report_label'],'ambiguous_low_confidence')
 def test_paired_and_split_support_do_not_double_count_templates(self):
  r=score_event(self.event(split=2,pairs=2,total=2));self.assertEqual(r['score'],40)
 def test_pair_only_support_is_capped(self):
  r=score_event(self.event(split=0,pairs=100,support='discordant_pairs_only'));self.assertEqual(r['score'],20);self.assertFalse(r['strong_candidate'])
 def test_unknown_assignment_is_penalized_not_treated_as_unambiguous(self):
  r=score_event(self.event(split=5,ambiguous=''));self.assertEqual(r['score'],25);self.assertFalse(r['strong_candidate'])
 def test_csv_preserves_ambiguous_alternatives_and_boolean_labels(self):
  rows=[dict(self.event(split=4),library_id='ONT:TEST',gene_pair='A--B'),dict(self.event(split=20,ambiguous=True),library_id='ONT:TEST',gene_pair='C--D'),dict(self.event(split=5),library_id='ONT:TEST2',gene_pair='E--F')]
  with tempfile.TemporaryDirectory() as d:
   result=write_report(Path(d),rows,{'status':'synthetic test','completed_libraries':2,'expected_libraries':2})
   with (Path(d)/'fusion_candidates_scored.csv').open() as h:export=list(csv.DictReader(h))
   self.assertEqual(len(export),3);self.assertEqual(result['good_candidate_label_count'],1);self.assertEqual(result['strong_candidate_count'],1)
   ambiguous=next(r for r in export if r['gene_pair']=='C--D');self.assertEqual(ambiguous['ambiguous_gene_assignment'],'True');self.assertEqual(ambiguous['strong_candidate'],'False');self.assertLessEqual(float(ambiguous['score']),25)
 def test_invalid_counts_rejected(self):
  with self.assertRaises(ValueError):score_event(self.event(split=5,total=3))
if __name__=='__main__':unittest.main()
