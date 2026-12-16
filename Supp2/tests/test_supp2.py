import sys,unittest,tempfile,subprocess
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import supp2 as f
import pysam

class ClassificationTests(unittest.TestCase):
 def test_classification_is_germline_specific(self):
  self.assertEqual(f.clinical_class('Pathogenic/Likely_pathogenic'),'P/LP')
  self.assertEqual(f.clinical_class('Pathogenic,_low_penetrance'),'Other')
  self.assertEqual(f.clinical_class('risk_factor'),'Other')
  self.assertEqual(f.clinical_class('Conflicting_classifications_of_pathogenicity'),'Conflicting')
  self.assertEqual(f.clinical_class('Uncertain_significance'),'VUS')
  self.assertEqual(f.clinical_class(''),'Other')
 def test_review_levels(self):
  self.assertEqual(f.review_stars('criteria_provided,_multiple_submitters,_no_conflicts'),2)
  self.assertEqual(f.review_stars('criteria_provided,_conflicting_classifications'),1)
  self.assertEqual(f.review_stars('reviewed_by_expert_panel'),3)
  self.assertEqual(f.review_stars('no_assertion_criteria_provided'),0)
 def test_interval_union_no_duplicate_transcripts(self):
  self.assertEqual(f.merge_intervals([(1,5),(2,4),(5,8),(10,12)]),[(1,8),(10,12)])
 def test_direct_genotype_gate(self):
  base={'direct_alt_gt':1,'direct_filter':'PASS','direct_dp':12,'direct_gq':30,'direct_alt_reads':4,'original_multiallelic':False}
  self.assertTrue(f.direct_qualifies(base))
  for k,v in [('direct_filter','LowEvidence'),('direct_dp',3),('direct_gq',None),('direct_alt_reads',1),('direct_alt_gt',0),('original_multiallelic',True)]:
   self.assertFalse(f.direct_qualifies(dict(base,**{k:v})))
 def test_read_gate_requires_independent_alt_both_strands(self):
  base={'read_review_status':'reviewed','read_dp':12,'read_alt':4,'alt_forward':2,'alt_reverse':2,'read_vaf':1/3,'direct_alt_copies':1,'direct_ploidy':2}
  self.assertTrue(f.read_qualifies(base))
  for k,v in [('read_dp',4),('read_alt',2),('alt_reverse',0),('read_vaf',.1),('read_review_status','not_reviewed'),('direct_alt_copies',0)]:
   self.assertFalse(f.read_qualifies(dict(base,**{k:v})))
  self.assertFalse(f.read_qualifies(dict(base,direct_alt_copies=2)))
  self.assertTrue(f.read_qualifies(dict(base,direct_alt_copies=2,read_vaf=.95)))
 def test_imputation_never_substitutes_for_reads(self):
  self.assertFalse(f.read_qualifies({'imputation_pass':1,'imputed_gp':1,'imputed_info':1}))
 def test_imputation_checks_called_genotype_probability(self):
  class Rec:pass
  r=Rec();r.info={'INFO_SCORE':.95};r.samples={'s':{'GT':(0,1),'GP':(.01,.98,.01)}}
  self.assertEqual(f.imputation_call(r)['imputation_pass'],1)
  r.samples={'s':{'GT':(0,1),'GP':(.98,.01,.01)}}
  self.assertEqual(f.imputation_call(r)['imputation_pass'],0)
  r.samples={'s':{'GT':(0,0),'GP':(.98,.01,.01)}}
  self.assertEqual(f.imputation_call(r)['imputed_alt_gt'],0)
  r.samples={'s':{'GT':(0,1),'GP':(.8,.98,.01)}}
  self.assertEqual(f.imputation_call(r)['imputation_pass'],0)

class ReadEvidenceTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
  self.seq='C'*70+'G'+'A'*30+'T'+'ACGT'*60
  self.fasta=self.root/'ref.fa';self.fasta.write_text('>chr1\n'+self.seq+'\n');pysam.faidx(str(self.fasta))
  self.header={'HD':{'VN':'1.6','SO':'coordinate'},'SQ':[{'SN':'chr1','LN':len(self.seq)}]}
 def tearDown(self):self.tmp.cleanup()
 def read(self,name,sequence,start=60,cigar=None,flag=0,mapq=60,bq=35):
  a=pysam.AlignedSegment();a.query_name=name;a.query_sequence=sequence;a.flag=flag;a.reference_id=0;a.reference_start=start;a.mapping_quality=mapq;a.cigarstring=cigar or f'{len(sequence)}M';a.query_qualities=[bq]*len(sequence);return a
 def bam(self,reads):
  p=self.root/'reads.bam'
  with pysam.AlignmentFile(str(p),'wb',header=self.header) as b:
   for r in sorted(reads,key=lambda x:x.reference_start):b.write(r)
  pysam.index(str(p));return pysam.AlignmentFile(str(p),'rb')
 def test_real_vcf_with_info_but_no_info_score(self):
  p=self.root/'imputed.vcf'
  p.write_text('##fileformat=VCFv4.2\n##contig=<ID=chr1,length=400>\n##INFO=<ID=INFO,Number=1,Type=Float,Description="Imputation information">\n##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n##FORMAT=<ID=GP,Number=G,Type=Float,Description="Genotype probabilities">\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\ts\nchr1\t81\t.\tA\tT\t.\tPASS\tINFO=0.95\tGT:GP\t0/1:0.01,0.98,0.01\n')
  with pysam.VariantFile(str(p)) as v:r=f.imputation_call(next(v))
  self.assertEqual(r['imputation_pass'],1)
 def test_mates_conflicts_duplicates_and_qualities(self):
  seq=self.seq[60:130];alt=seq[:20]+'T'+seq[21:]
  rr=[self.read('a',alt),self.read('b',alt,flag=16),self.read('mate',alt),self.read('mate',alt,flag=16),self.read('conflict',alt),self.read('conflict',seq,flag=16),self.read('reference',seq),self.read('dup',alt,flag=1024),self.read('mq',alt,mapq=10),self.read('bq',alt,bq=5),self.read('supp',alt,flag=2048)]
  with self.bam(rr) as b,pysam.FastaFile(str(self.fasta)) as ref:r=f.read_alleles(b,('chr1',81,'A','T'),ref)
  self.assertEqual((r['read_dp'],r['read_ref'],r['read_alt'],r['read_conflict']),(4,1,3,1))
  self.assertEqual((r['alt_forward'],r['alt_reverse']),(2,1))
 def test_positive_read_supported_heterozygous_candidate(self):
  seq=self.seq[60:130];alt=seq[:20]+'T'+seq[21:]
  reads=[self.read('ref'+str(i),seq,flag=16 if i%2 else 0) for i in range(8)]
  reads += [self.read('alt'+str(i),alt,flag=16 if i%2 else 0) for i in range(4)]
  with self.bam(reads) as b,pysam.FastaFile(str(self.fasta)) as ref:r=f.read_alleles(b,('chr1',81,'A','T'),ref)
  r.update(direct_alt_gt=1,direct_filter='PASS',direct_dp=12,direct_gq=40,direct_alt_reads=4,direct_alt_copies=1,direct_ploidy=2,original_multiallelic=False)
  self.assertEqual((r['read_dp'],r['read_alt']),(12,4))
  self.assertTrue(f.direct_qualifies(r) and f.read_qualifies(r))
 def test_shifted_insertion_is_not_counted_as_reference(self):
  seq=self.seq[60:130];alt=seq[:25]+'A'+seq[25:]
  with self.bam([self.read('alt',alt,cigar='25M1I45M'),self.read('ref',seq)]) as b,pysam.FastaFile(str(self.fasta)) as ref:
   k=f.normalize_allele('chr1',85,'A','AA',ref);r=f.read_alleles(b,k,ref)
  self.assertEqual(k,('chr1',71,'G','GA'));self.assertEqual((r['read_ref'],r['read_alt']),(1,1))
 def test_shifted_deletion_is_not_counted_as_reference(self):
  seq=self.seq[60:130];alt=seq[:25]+seq[26:]
  with self.bam([self.read('alt',alt,cigar='25M1D44M'),self.read('ref',seq)]) as b,pysam.FastaFile(str(self.fasta)) as ref:
   k=f.normalize_allele('chr1',85,'AA','A',ref);r=f.read_alleles(b,k,ref)
  self.assertEqual(k,('chr1',71,'GA','G'));self.assertEqual((r['read_ref'],r['read_alt']),(1,1))
 def test_normalization_matches_bcftools(self):
  variants=[(80,'A','AA'),(90,'AA','A'),(110,self.seq[109:112],self.seq[109]),(120,self.seq[119],self.seq[119]+'AC')]
  p=self.root/'raw.vcf';p.write_text('##fileformat=VCFv4.2\n##contig=<ID=chr1,length='+str(len(self.seq))+'>\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n'+''.join(f'chr1\t{pos}\t.\t{ref}\t{alt}\t.\tPASS\t.\n' for pos,ref,alt in variants))
  result=subprocess.run(['bcftools','norm','-f',str(self.fasta),str(p)],capture_output=True,text=True,check=True)
  expected=[(x[0],int(x[1]),x[3],x[4]) for line in result.stdout.splitlines() if not line.startswith('#') for x in [line.split('\t')]]
  with pysam.FastaFile(str(self.fasta)) as ref:actual=[f.normalize_allele('chr1',pos,r,a,ref) for pos,r,a in variants]
  self.assertEqual(actual,expected)
if __name__=='__main__':unittest.main()
