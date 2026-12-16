import importlib.util,sys,tempfile,unittest
from pathlib import Path
spec=importlib.util.spec_from_file_location('fig2',Path(__file__).resolve().parents[1]/'scripts/fig2.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
class ScientificSemantics(unittest.TestCase):
 def test_missing_gt(self):self.assertIsNone(m.allele_gt({'GT':(0,None)},('A','C')))
 def test_unphased_exact_genotype(self):self.assertEqual(m.allele_gt({'GT':(1,0)},('A','C')),'A/C')
 def test_ref_different_alt(self):self.assertEqual(m.allele_gt({'GT':(0,2)},('A','C','T')),'A/T')
 def test_missing_denominator(self):self.assertEqual(m.wilson(0,0),(None,None,None))
 def test_wilson_not_certainty(self):p,a,b=m.wilson(1,1);self.assertEqual(p,1);self.assertLess(a,.3);self.assertAlmostEqual(b,1)
 def test_zero_concordance(self):self.assertEqual(m.wilson(0,10)[0],0)
 def test_no_imputation_as_reads(self):self.assertFalse(m.candidate_rules({'caller_filter':'PASS','imputed_DS':2,'caller_dp':1,'caller_alt':1}))
 def test_filtered_rejected(self):self.assertFalse(m.candidate_rules({'caller_filter':'NonSomatic','caller_dp':20,'caller_alt':10}))
 def test_pass_requires_alt(self):self.assertFalse(m.candidate_rules({'caller_filter':'PASS','caller_dp':20,'caller_alt':2}))
 def test_read_candidate(self):self.assertTrue(m.candidate_rules({'caller_filter':'PASS','caller_dp':10,'caller_alt':3}))
 def test_snv_scope(self):self.assertTrue(m.is_snv({'chrom':'chr1','pos':1,'ref':'A','alt':'T'}));self.assertFalse(m.is_snv({'chrom':'chr1','pos':1,'ref':'A','alt':'AT'}))
 def test_autosome_scope(self):self.assertFalse(m.is_snv({'chrom':'chrX','pos':1,'ref':'A','alt':'T'}))
 def test_missing_number(self):self.assertIsNone(m.num('.'));self.assertIsNone(m.num('nan'))
 def test_coding_boundaries(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'refgene';p.write_text('0\tNM_TEST\tchr1\t-\t0\t100\t10\t90\t2\t0,70,\t30,100,\t0\tGENE\tcmpl\tcmpl\t0,0,\n')
   a=m.CodingIntervals(p)
   self.assertEqual(a.genes('chr1',10),[]);self.assertEqual(a.genes('chr1',11),['GENE']);self.assertEqual(a.genes('chr1',30),['GENE']);self.assertEqual(a.genes('chr1',31),[]);self.assertEqual(a.genes('chr1',70),[]);self.assertEqual(a.genes('chr1',71),['GENE']);self.assertEqual(a.genes('chr1',91),[])
 def test_exact_allele_no_missing_to_reference(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'test.vcf';p.write_text('##fileformat=VCFv4.2\n##contig=<ID=chr1,length=100>\n##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS\nchr1\t10\t.\tA\tC\t30\tPASS\t.\tGT\t0/1\n')
   z=str(p)+'.gz';m.pysam.tabix_compress(str(p),z,force=True);m.pysam.tabix_index(z,preset='vcf',force=True)
   with m.pysam.VariantFile(z) as h:self.assertIsNone(m.exact(h,('chr1',10,'A','T')));self.assertIsNotNone(m.exact(h,('chr1',10,'A','C')))

class ImputationAndReadEvidence(unittest.TestCase):
 def record(self,gp=(.02,.96,.02),gt=(0,1)):
  h=m.pysam.VariantHeader();h.contigs.add('chr1',length=100);h.add_sample('S');h.formats.add('GT',1,'String','Genotype');h.formats.add('GP','G','Float','Posterior');h.info.add('INFO_SCORE',1,'Float','Quality')
  r=h.new_record(contig='chr1',start=9,alleles=('A','C'));r.samples['S']['GT']=gt;r.samples['S']['GP']=gp;r.info['INFO_SCORE']=.9;return r
 def test_quilt_info_score_header(self):self.assertEqual(m.imputed_gt(self.record()),'A/C')
 def test_called_genotype_probability(self):self.assertIsNone(m.imputed_gt(self.record(gp=(.96,.02,.02))))
 def test_invalid_probability_sum(self):self.assertIsNone(m.imputed_gt(self.record(gp=(.5,.96,.5))))
 def test_missing_imputation(self):self.assertIsNone(m.imputed_gt(None))
 def test_read_templates_and_filters(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'test.bam';header={'HD':{'VN':'1.6','SO':'coordinate'},'SQ':[{'SN':'chr1','LN':1000}]}
   reads=[('same','C',0,60,30),('same','C',0,60,30),('reverse','C',16,60,30),('ref','A',0,60,30),('conflict','C',0,60,30),('conflict','A',0,60,30),('mapq','C',0,29,30),('baseq','C',0,60,19),('duplicate','C',1024,60,30),('supplementary','C',2048,60,30)]
   with m.pysam.AlignmentFile(str(p),'wb',header=header) as bam:
    for name,base,flag,mq,bq in reads:
     a=m.pysam.AlignedSegment();a.query_name=name;a.query_sequence='AAAA'+base+'AAAAA';a.flag=flag;a.reference_id=0;a.reference_start=95;a.mapping_quality=mq;a.cigar=[(0,10)];a.query_qualities=[bq]*10;bam.write(a)
   m.pysam.index(str(p))
   with m.pysam.AlignmentFile(str(p),'rb') as bam:r=m.read_support(bam,('chr1',100,'A','C'))
   self.assertEqual((r['read_dp'],r['read_alt'],r['read_ref'],r['read_conflict']),(3,2,1,1));self.assertEqual((r['alt_forward'],r['alt_reverse']),(1,1))

if __name__=='__main__':unittest.main()
