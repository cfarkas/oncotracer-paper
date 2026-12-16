"""Native screening classification; synthetic read evidence only."""
import csv,json,sys,tempfile,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import fusion_classification as fc
import test_fusion_analysis as fixture
alignment=fixture.alignment
read_csv=fixture.read_csv

class NativeClassificationTests(unittest.TestCase):
    setUp=fixture.FusionTests.setUp
    tearDown=fixture.FusionTests.tearDown
    execute=fixture.FusionTests.execute
    lib=fixture.FusionTests.lib
    def test_native_good_and_strong_and_control_flags(self):
        libs=[self.lib('good',[alignment('g'+str(i)) for i in range(4)]),self.lib('strong',[alignment('s'+str(i)) for i in range(5)]),self.lib('normal',[alignment('c')],role='control')]
        _,out=self.execute(libs)
        rows={r['sample']:r for r in read_csv(out/'sample_fusion_candidates.csv')}
        self.assertEqual(rows['good']['report_label'],'good_candidate');self.assertEqual(rows['strong']['report_label'],'strong_candidate')
        self.assertEqual(rows['strong']['score'],'100')
        self.assertEqual(rows['strong']['control_breakpoint_any_split_library_count'],'1')
        self.assertEqual(rows['strong']['control_breakpoint_supported_library_count'],'0')
        self.assertIn('REPEATED_SPLIT_ALIGNMENT_PATTERN',rows['strong']['review_flags'])
        self.assertIn('SINGLE_SPLIT_ALIGNMENT_GEOMETRY',rows['strong']['review_flags'])
        self.assertEqual(len(read_csv(out/'good_fusion_candidates.csv')),1)
        self.assertEqual(len(read_csv(out/'strong_fusion_candidates.csv')),1)
        self.assertEqual(len(read_csv(out/'fusion_evidence_complete.csv')),10)
        self.assertEqual(len(read_csv(out/'sample_candidate_summary.csv')),3)
    def test_same_gene_pair_different_breakpoint_does_not_match(self):
        _,out=self.execute([self.lib('tumor',[alignment('x'+str(i)) for i in range(5)]),self.lib('control',[alignment('c',start=2500,sa='chr2,2501,+,50S50M,60,0;')],role='control')])
        row=next(r for r in read_csv(out/'sample_fusion_candidates.csv') if r['sample']=='tumor')
        self.assertEqual(row['control_breakpoint_any_split_library_count'],'0')
    def test_single_library_control_does_not_match_itself(self):
        _,out=self.execute([self.lib('control',[alignment('c'+str(i)) for i in range(5)],role='control')])
        row=read_csv(out/'strong_fusion_candidates.csv')[0]
        self.assertEqual(row['control_breakpoint_any_split_library_count'],'0');self.assertIn('CONTROL_SAMPLE',row['review_flags'])
    def test_reclassify_keeps_raw_evidence_and_rejects_tampering(self):
        import subprocess
        _,out=self.execute([self.lib('tumor',[alignment('x'+str(i)) for i in range(4)])])
        original=out.resolve();before=(original/'fusion_evidence_complete.csv').read_bytes()
        command=[sys.executable,str(Path(__file__).resolve().parents[1]/'fusion_analysis.py'),'--reclassify-export',str(original),'--outdir',str(out.parent)]
        result=subprocess.run(command,capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual((out/'fusion_evidence_complete.csv').read_bytes(),before)
        self.assertEqual(read_csv(out/'good_fusion_candidates.csv')[0]['gene_pair'],'GENEA--GENEB')
        (original/'sample_fusion_candidates.csv').write_text('tampered\n')
        result=subprocess.run(command,capture_output=True,text=True)
        self.assertNotEqual(result.returncode,0);self.assertIn('checksum mismatch',result.stderr)
    def test_excluded_control_not_used_and_absent_from_summary(self):
        exclusion=self.root/'excluded.tsv';exclusion.write_text('library_id\nFFPE:normal\n')
        _,out=self.execute([self.lib('tumor',[alignment('x'+str(i)) for i in range(4)]),self.lib('normal',[alignment('c')],role='control')],['--exclude-libraries',str(exclusion)])
        row=read_csv(out/'good_fusion_candidates.csv')[0]
        self.assertEqual(row['control_comparison_status'],'no_eligible_control_libraries')
        self.assertEqual(row['control_breakpoint_any_split_library_count'],'0')
        self.assertEqual([r['sample'] for r in read_csv(out/'sample_candidate_summary.csv')],['tumor'])

class GeometryTests(unittest.TestCase):
    def evidence(self,name,offset=0):return dict(evidence_type='split_read',read_group='r',read_name=name,alignment_start_a_1based=1+offset,alignment_end_a_1based=50,alignment_start_b_1based=100,alignment_end_b_1based=150+offset,alignment_strand_a='+',alignment_strand_b='-')
    def test_same_template_twice_not_repeated_across_templates(self):
        self.assertFalse(fc.alignment_review([self.evidence('a'),self.evidence('a')])['repeated_alignment_pattern'])
    def test_partial_repetition_flagged_even_with_multiple_geometries(self):
        r=fc.alignment_review([self.evidence('a'),self.evidence('b'),self.evidence('c',3)])
        self.assertTrue(r['repeated_alignment_pattern']);self.assertFalse(r['single_split_alignment_geometry']);self.assertEqual(r['maximum_templates_per_alignment_geometry'],2)
    def test_geometry_diversity_preserves_unflagged_status(self):
        r=fc.alignment_review([self.evidence('a'),self.evidence('b',3)])
        self.assertFalse(r['repeated_alignment_pattern']);self.assertEqual(r['distinct_split_alignment_geometries'],2)
if __name__=='__main__':unittest.main()
