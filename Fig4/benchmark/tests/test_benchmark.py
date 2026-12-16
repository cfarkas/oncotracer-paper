import csv, hashlib, json, os, subprocess, sys, tempfile, unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
import gather_methylome_data as gather
from benchmark_models import fit, PYTHON_METHODS
from benchmark_methylomes import counts
from summarize_methylome_benchmark import conditional_candidate, POLICY
from extract_methylome_markers import flags
from prepare_methylome_atlases import map_probe

class ResourceTests(unittest.TestCase):
 def test_paths_stay_inside_destination(self):
  with tempfile.TemporaryDirectory() as d:
   for name in ['../escape','/etc/passwd','a/../../escape']:
    with self.assertRaises(ValueError):gather.safe_destination(d,name)
   Path(d,'link').symlink_to('/tmp')
   with self.assertRaises(ValueError):gather.safe_destination(d,'link/file')
 def test_corrupt_cache_fails_without_overwrite(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d,'matrix.tsv');p.write_text('corrupt')
   artifact=dict(id='test',resource='test',kind='reference_data',path='matrix.tsv',url='https://example.org/matrix.tsv',sha256=hashlib.sha256(b'expected').hexdigest())
   result=gather.Gather(d,1000,1000,offline=True).one(artifact)
   self.assertEqual(result['status'],'failed');self.assertEqual(p.read_text(),'corrupt')
 def test_offline_missing_is_explicit(self):
  with tempfile.TemporaryDirectory() as d:
   a=dict(id='test',resource='test',kind='reference_data',path='matrix.tsv',url='https://example.org/matrix.tsv',sha256='x')
   self.assertEqual(gather.Gather(d,1000,1000,offline=True).one(a)['status'],'missing_offline')
 def test_git_lfs_pointer_is_not_data(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d,'data');p.write_text('version https://git-lfs.github.com/spec/v1\n')
   with self.assertRaises(ValueError):gather.verify(p,{'sha256':gather.digest_file(p)})
 def test_catalog_has_checksums_and_unique_ids(self):
  gather.validate_catalog(json.loads((ROOT/'inputs/methylome_resources.json').read_text()))

class EvidenceTests(unittest.TestCase):
 def test_whole_read_weights_preserve_marker_membership(self):
  z=dict(read_idx=np.array([0,0,1]),marker_idx=np.array([0,1,0]),m80=np.array([1,0,1]),n80=np.ones(3))
  m,n=counts(z,2,np.array([3,0]));np.testing.assert_array_equal(m,[3,0]);np.testing.assert_array_equal(n,[3,3])
 def test_confidence_masks_monotone(self):
  for value in np.arange(256)/256:
   f=flags(value);self.assertGreaterEqual(f&1,(f>>2)&1);self.assertGreaterEqual((f>>2)&1,(f>>4)&1)
   for shift in [0,2,4]:self.assertGreaterEqual((f>>shift)&1,(f>>(shift+1))&1)
 def test_full_dyad_mapping_and_alt_rejection(self):
  class Lift:
   def __init__(self,offset=0,chrom='chr1'):self.offset=offset;self.chrom=chrom
   def convert_coordinate(self,chrom,pos):return [(self.chrom,pos+self.offset,'+',1)]
  class Fasta:
   def fetch(self,chrom,start,end):return 'CG' if start==120 else 'GC'
  mapped,reason=map_probe({'chr':'chr1','pos':'101'},Lift(20),Lift(-20),Fasta())
  self.assertEqual(mapped,dict(chrom='chr1',start=120,end=122))
  mapped,reason=map_probe({'chr':'chr1','pos':'101'},Lift(20,'chr1_alt'),Lift(-20),Fasta())
  self.assertIsNone(mapped);self.assertEqual(reason,'nonprimary_hg38_target')
 def test_numerical_recovery_with_missing_markers(self):
  rng=np.random.default_rng(11);A=rng.uniform(.01,.99,(200,4));w=np.array([.1,.2,.3,.4]);n=np.full(200,10000.);m=np.round(n*(A@w));n[::3]=0;m[::3]=0
  for method in PYTHON_METHODS:
   result=fit(method,A,m,n);self.assertTrue(np.all(result>=0));self.assertAlmostEqual(result.sum(),1)
   np.testing.assert_allclose(result,w,atol=.025)
 def test_rank_deficient_reference_abstains(self):
  for method in PYTHON_METHODS:
   with self.assertRaises(ValueError):fit(method,np.ones((100,3))*.5,np.ones(100),np.ones(100)*2)

class ConditionalEvidenceTests(unittest.TestCase):
 def test_indistinguishable_children_rejected(self):
  model=dict(cells=['A','B'],full=np.array([.3,.7]),bootstrap=np.tile([.3,.7],(100,1)),half=np.tile([.3,.7],(20,1)),
             gate_failures=[],A=np.ones((100,2))*.5,observed=np.ones(100,dtype=bool))
  ratio,failures,width,markers=conditional_candidate(model,[['A'],['B']]);self.assertIn('insufficient_discriminating_markers',failures)

class NativeAdapterTests(unittest.TestCase):
 def test_r_adapters_known_mixture(self):
  with tempfile.TemporaryDirectory(dir=ROOT/'benchmark/cache') as d:
   d=Path(d);rng=np.random.default_rng(55);A=rng.uniform(.03,.97,(120,3));w=np.array([.2,.5,.3]);N=np.full((1,120),100000);M=np.round((A@w)*N)
   with (d/'reference.tsv').open('w') as f:
    writer=csv.writer(f,delimiter='\t');writer.writerow(['marker_id','A','B','C']);writer.writerows([[f'm{i}',*a] for i,a in enumerate(A)])
   import gzip
   for name,arr in [('methylated',M),('total',N)]:
    with gzip.open(d/(name+'.tsv.gz'),'wt') as f:np.savetxt(f,arr,delimiter='\t',fmt='%.0f',header='\t'.join('m'+str(i) for i in range(120)),comments='')
   (d/'scenarios.tsv').write_text('scenario\treplicate\tholdout_fold\nfull\t0\t-1\n')
   from benchmark_models import R_METHODS
   job=dict(root=str(ROOT),sample='synthetic',atlas='synthetic',methods=R_METHODS,seed=55,reference=str(d/'reference.tsv'),methylated=str(d/'methylated.tsv.gz'),total=str(d/'total.tsv.gz'),scenarios=str(d/'scenarios.tsv'),output=str(d/'output.tsv'))
   (d/'job.json').write_text(json.dumps(job));run=subprocess.run(['/usr/bin/Rscript',str(ROOT/'scripts/benchmark_r_methods.R'),str(d/'job.json')],capture_output=True,text=True)
   self.assertEqual(run.returncode,0,run.stdout+run.stderr)
   with (d/'output.tsv').open() as f:rows=list(csv.DictReader(f,delimiter='\t'))
   self.assertEqual(len(rows),len(R_METHODS))
   for r in rows:
    self.assertEqual(r['status'],'completed',r['method']+': '+r['error']);np.testing.assert_allclose([float(r['f'+str(i)]) for i in range(3)],w,atol=.025,err_msg=r['method'])
if __name__=='__main__':unittest.main()
