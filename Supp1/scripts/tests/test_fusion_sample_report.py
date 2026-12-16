import csv, sys, tempfile, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'lib'))
from fusion_sample_report import same_breakpoint, comparison_groups, evidence_summary, verified_rows, sha

class SampleReportTests(unittest.TestCase):
    def event(self, **changes):
        row=dict(library_id='FFPE:T1',collection='FFPE',sample='T1',specimen_id='S1',role='tumor',gene_pair='A--B',chrom_a='1',chrom_b='2',side_a='left',side_b='right',breakend_a_min_1based='100',breakend_a_max_1based='110',breakend_b_min_1based='1000',breakend_b_max_1based='1010',split_templates='4',discordant_pair_templates='0',unique_templates='4',support_class='split_read_supported_candidate',event_id='FFPE:T1:event-1')
        return dict(row,**changes)
    def test_same_pair_at_other_breakpoint_is_not_control_match(self):
        tumor=self.event()
        control=self.event(library_id='Illumina_fresh:C1',collection='Illumina_fresh',role='control',breakend_a_min_1based='10000',breakend_a_max_1based='10010')
        groups=comparison_groups(tumor,[control])
        self.assertEqual(groups['control_breakpoint_any_split'],[])
        self.assertEqual(len(groups['same_gene_pair_control_any_split']),1)
    def test_breakpoint_boundaries_and_sides(self):
        a=self.event()
        b=self.event(breakend_a_min_1based='600',breakend_a_max_1based='600')
        self.assertTrue(same_breakpoint(a,b))
        self.assertFalse(same_breakpoint(a,dict(b,breakend_a_max_1based='601')))
        self.assertFalse(same_breakpoint(a,dict(a,side_b='left')))
    def test_one_split_in_control_is_retained_without_upgrading_support(self):
        a=self.event();b=self.event(library_id='Illumina_fresh:C1',collection='Illumina_fresh',specimen_id='C1',role='control',split_templates='1',support_class='below_support_threshold')
        g=comparison_groups(a,[a,b]);self.assertEqual(len(g['control_breakpoint_any_split']),1)
        self.assertEqual(g['control_breakpoint_supported'],[])
        self.assertEqual(g['same_specimen_other_platform_any_split'],[])
    def test_cross_platform_needs_explicit_specimen_identity(self):
        a=self.event();b=self.event(library_id='ONT:T1',collection='ONT')
        self.assertEqual(len(comparison_groups(a,[b])['same_specimen_other_platform_any_split']),1)
        self.assertEqual(comparison_groups(dict(a,specimen_id=''),[dict(b,specimen_id='')])['same_specimen_other_platform_any_split'],[])
    def test_identical_alignment_geometry_does_not_reduce_original_template_count(self):
        rows=[]
        for i in range(4):
            rows.append(dict(evidence_type='split_read',read_group='r',read_name=f'q{i}',alignment_start_a_1based=1,alignment_end_a_1based=100,alignment_start_b_1based=1000,alignment_end_b_1based=1100,alignment_strand_a='+',alignment_strand_b='-',mapq_a=60,mapq_b=60,anchor_bases_a=100,anchor_bases_b=100,junction_source='SA_tag'))
        original=self.event();result=evidence_summary(rows,original)
        self.assertEqual(result['distinct_split_alignment_geometries'],1)
        self.assertEqual(original['split_templates'],'4')
        with self.assertRaisesRegex(ValueError,'template-count mismatch'):
            evidence_summary(rows[:3],original)
    def test_checksum_and_row_count_must_match(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'input.csv';p.write_text('library,value\nA,1\n')
            receipt={'sha256':sha(p),'rows':1}
            self.assertEqual(len(list(verified_rows(p,receipt))),1)
            p.write_text('library,value\nA,2\n')
            with self.assertRaisesRegex(ValueError,'Checksum mismatch'):
                list(verified_rows(p,receipt))
            with self.assertRaisesRegex(ValueError,'Row count mismatch'):
                list(verified_rows(p,{'sha256':sha(p),'rows':2}))
if __name__=='__main__':unittest.main()
