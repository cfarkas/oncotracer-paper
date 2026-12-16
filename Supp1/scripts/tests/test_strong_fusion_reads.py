import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'lib'))
import pysam
from strong_fusion_reads import reverse_complement,forward_sequence,normalized_split,six_frames,feature_at

class SequenceTests(unittest.TestCase):
 def test_reverse_flag_restores_original_orientation_and_quality_order(self):
  r=pysam.AlignedSegment();r.query_name='x';r.query_sequence='AACG';r.query_qualities=[10,20,30,40];r.flag=16;r.cigarstring='4M'
  self.assertEqual(forward_sequence(r),('CGTT',[40,30,20,10]))
 def test_hard_clips_are_missing_bases_not_invented_sequence(self):
  r=pysam.AlignedSegment();r.query_name='x';r.query_sequence='AACG';r.query_qualities=[10,20,30,40];r.flag=16;r.cigarstring='5H4M3H'
  seq,q=forward_sequence(r);self.assertEqual(seq,'NNNCGTTNNNNN');self.assertEqual(q[:3],[None]*3);self.assertEqual(q[-5:],[None]*5)
 def evidence(self,a='50M50S',b='50S50M',gap=0):
  return dict(chrom_a='1',chrom_b='2',alignment_start_a_1based='101',alignment_start_b_1based='201',alignment_strand_a='+',alignment_strand_b='+',cigar_a=a,cigar_b=b,mapq_a='60',mapq_b='60',query_gap_bases=str(gap))
 def test_display_normalization_reverses_the_entire_observed_read(self):
  r=normalized_split(self.evidence(a='50S50M',b='50M50S'),'C'*50+'A'*50,list(range(100)))
  self.assertTrue(r['display_reverse_complemented']);self.assertEqual(r['sequence'],'T'*50+'G'*50);self.assertEqual(r['a_query_start'],0);self.assertEqual(r['b_query_start'],50);self.assertEqual(r['qualities'][0],99)
 def test_overlap_is_retained_as_an_uncertain_interval(self):
  r=normalized_split(self.evidence(a='60M40S',b='50S50M',gap=-10),'A'*100,[30]*100)
  self.assertEqual((r['overlap_start'],r['overlap_end'],r['query_gap']),(50,60,-10))
 def test_standard_genetic_code_and_stop_codons(self):
  r={x['frame']:x for x in six_frames('ATGAAATAA')};self.assertEqual(r['+1']['amino_acids'],'MK*');self.assertEqual(r['-1']['amino_acids'],'LFH');self.assertEqual(len(r),6)
 def test_ambiguous_bases_translate_to_x(self):
  self.assertEqual(six_frames('ATGNNNTAA')[0]['amino_acids'],'MX*')
 def test_annotation_keeps_introns_utr_and_coding_exons_distinct(self):
  t=dict(tx_start=100,tx_end=400,cds_start=150,cds_end=350,exons=[(100,200),(300,400)])
  self.assertEqual(feature_at(t,100),'outside_transcript');self.assertEqual(feature_at(t,101),'UTR');self.assertEqual(feature_at(t,151),'coding_exon');self.assertEqual(feature_at(t,201),'intron')
 def test_noncoding_transcript_is_not_a_coding_exon(self):
  t=dict(tx_start=100,tx_end=200,cds_start=200,cds_end=200,exons=[(100,200)])
  self.assertEqual(feature_at(t,150),'noncoding_exon')
if __name__=='__main__':unittest.main()
