import sys,tempfile,unittest
from pathlib import Path
import pysam
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'lib'))
from coverage_data import measure_bam,depth_label,select_library

class CoverageTests(unittest.TestCase):
 def test_integral_excludes_clipping_indels_low_mapq_duplicates_and_other_chromosomes(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'reads.bam'
   header={'HD':{'VN':'1.6'},'SQ':[{'SN':'chr1','LN':1000},{'SN':'chrX','LN':1000}]}
   with pysam.AlignmentFile(p,'wb',header=header) as out:
    # 20 aligned bases each; insertions, deletions, skips and clips do not add aligned bases.
    for i,(flag,mapq,tid) in enumerate([(0,20,0),(0,19,0),(1024,60,0),(256,60,0),(512,60,0),(2048,60,0),(0,60,1),(0,60,0)]):
     r=pysam.AlignedSegment(out.header);r.query_name=str(i);r.flag=flag;r.reference_id=tid;r.reference_start=10;r.mapping_quality=mapq
     r.cigartuples=[(4,3),(0,10),(1,2),(7,5),(2,7),(8,5),(3,8),(4,2)];r.query_sequence='A'*27;r.query_qualities=pysam.qualitystring_to_array('I'*27);out.write(r)
   result=measure_bam(p,lengths={'1':1000})
   self.assertEqual(result['aligned_bases'],40);self.assertEqual(result['retained_reads'],2);self.assertAlmostEqual(result['mean_depth_x'],.04)
 def test_empty_alignment_is_measured_zero_not_missing(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'empty.bam'
   with pysam.AlignmentFile(p,'wb',header={'SQ':[{'SN':'1','LN':1000}]}):pass
   self.assertEqual(measure_bam(p,lengths={'1':1000})['mean_depth_x'],0)
 def test_assembly_mismatch_is_rejected(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'wrong.bam'
   with pysam.AlignmentFile(p,'wb',header={'SQ':[{'SN':'chr1','LN':999}]}):pass
   with self.assertRaises(ValueError):measure_bam(p,lengths={'1':1000})
 def test_illumina_preferred_without_combining_reads(self):
  row={'library_id':'ONT:X','collection':'ONT','linked_illumina_libraries':'Illumina_fresh:X'}
  self.assertEqual(select_library(row),'Illumina_fresh:X')
  row['linked_illumina_libraries']='';self.assertEqual(select_library(row),'ONT:X')
  row['linked_illumina_libraries']='Illumina_fresh:X;FFPE:X'
  with self.assertRaises(ValueError):select_library(row)
 def test_tiny_nonzero_depth_does_not_look_like_zero(self):
  self.assertEqual(depth_label(.00001),'<0.01×');self.assertEqual(depth_label(0),'0.00×');self.assertEqual(depth_label(.1234),'0.12×')

if __name__=='__main__':unittest.main()
