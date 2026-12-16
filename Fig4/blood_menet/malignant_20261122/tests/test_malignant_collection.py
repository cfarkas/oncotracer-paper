import gzip, hashlib, importlib, io, json, shutil, sys, tempfile, threading, unittest
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import malignant_common as common
prepare=importlib.import_module('01_prepare_malignant_collection')
download=importlib.import_module('02_download_malignant_collection')

def record(source='AML',**kw):
 r=dict(title=[source],source_name_ch1=[source],organism_ch1=['Homo sapiens'],
        molecule_ch1=['genomic DNA'],library_strategy=['Bisulfite-Seq'],characteristics_ch1=['disease: '+source])
 r.update(kw);return r

def payload(name,size,md5=''):
 return dict(url='https://ftp.sra.ebi.ac.uk/vol1/fastq/SRR000/000/SRR000000/'+name,
  expected_bytes=size,publisher_md5=md5,relative_path='ENA/'+name,kind='ENA_FASTQ',bundle='SRR000000',
  annotations=dict(ENA=dict(library_layout='PAIRED')))

class Labels(unittest.TestCase):
 def test_all_word_not_disease(self):
  self.assertEqual(common.disease_label('All-cause mortality in all blood samples'),'')
  self.assertEqual(common.disease_label('ALL patients'),'ALL_unspecified')
 def test_explicit_leukemia_types(self):
  for source,label in [('pre-B cell acute lymphoblastic leukemia','B-ALL'),('T-cell acute lymphoblastic leukaemia','T-ALL'),('acute myeloid leukaemia','AML')]:
   self.assertEqual(common.classify(record(source))['disease'],label)
 def test_diagnosis_is_not_purity(self):
  s=common.classify(record('AML'))
  self.assertFalse(s['malignant_fraction_ground_truth']);self.assertTrue(s['requires_training_audit'])
  self.assertEqual(s['role'],'malignant_bulk_disease_classifier_candidate')
 def test_normal_remission_and_cell_lines(self):
  self.assertEqual(common.classify(record('healthy donor'),'AML cohort')['disease'],'Normal')
  self.assertEqual(common.classify(record('AML in remission'))['role'],'remission_followup')
  self.assertEqual(common.classify(record('K562'),'AML')['model_system'],'cell_line')
 def test_associated_compartments_not_malignant(self):
  for source in ['CAR-T cells from ALL patient','mesenchymal stromal cells from AML']:
   self.assertEqual(common.classify(record(source))['role'],'associated_nonmalignant_compartment')
 def test_primary_cd34_not_cell_line(self):
  s=common.classify(record('MDS bone marrow',characteristics_ch1=['cell line: CD34+','disease: MDS']))
  self.assertEqual(s['model_system'],'primary_or_bulk')
 def test_assay_and_species_exclusions(self):
  for changes in [dict(organism_ch1=['Mus musculus']),dict(molecule_ch1=['total RNA']),dict(library_strategy=['ATAC-seq'])]:
   self.assertEqual(common.classify(record(**changes))['admission'],'excluded')
  self.assertEqual(common.classify(record(),assay='5hmC-Seal')['admission'],'excluded')
 def test_mixed_study_other_assay_not_admitted(self):
  s=common.classify(record('ALL CUT&TAG_H3K27ac',library_strategy=['OTHER'],extract_protocol_ch1=['CUT & TAG experiments'],data_processing=['Peaks called by MACS2']),series_type='Methylation profiling by high throughput sequencing')
  self.assertEqual(s['admission'],'excluded')
  self.assertFalse(common.useful_filename('https://ftp.ncbi.nlm.nih.gov/geo/test/CUT_TAG.MACS2.peaks.txt.gz'))
 def test_antibody_enrichment_is_not_beta_reference(self):
  s=common.classify(record('CLL methylation',library_strategy=[],label_protocol_ch1=['DNA immunoprecipitated with anti-5 methyl cytidine antibody']),series_type='Methylation profiling by high throughput sequencing')
  self.assertEqual(s['exclusion'],'enrichment_signal_not_direct_CpG_fraction')
 def test_ambiguous_sample_kept_for_audit(self):
  s=common.classify(record('specimen 1'),'AML cohort')
  self.assertEqual(s['role'],'unresolved_sample_label')
 def test_donor_and_single_cell_preserved(self):
  s=common.classify(record(characteristics_ch1=['disease: AML','patient id: P123']),'single-cell AML methylomes')
  self.assertEqual(s['donor'],'P123');self.assertTrue(s['single_cell'])

class Selection(unittest.TestCase):
 def bundle(self,name,size,study='GSE1'):
  return dict(bundle=name,accession=study,sample=name,priority=0,files=[dict(url=name+'_1',expected_bytes=size,publisher_md5=''),dict(url=name+'_2',expected_bytes=size,publisher_md5='')])
 def test_pair_not_split_at_budget(self):
  b=self.bundle('R1',60)
  chosen,total,deferred=prepare.select_bundles([b],100)
  self.assertEqual(chosen,[]);self.assertEqual(total,0)
 def test_budget_and_study_round_robin(self):
  bs=[self.bundle('R1',20),self.bundle('R2',20),self.bundle('R3',20,'GSE2')]
  chosen,total,_=prepare.select_bundles(bs,80)
  self.assertEqual([b['bundle'] for b in chosen],['R1','R3']);self.assertEqual(total,80)
 def test_donors_before_replicate_lanes(self):
  bs=[self.bundle('A1',10),self.bundle('A2',10),self.bundle('B1',10)]
  for b,donor in zip(bs,['P1','P1','P2']):b['donor']=donor
  chosen,total,_=prepare.select_bundles(bs,40)
  self.assertEqual([b['bundle'] for b in chosen],['A1','B1'])
 def test_duplicate_content_not_selected_twice(self):
  a=self.bundle('R1',20);b=self.bundle('R2',20,'GSE2')
  for f,h in zip(a['files'],['a','b']):f['publisher_md5']=h
  for f,h in zip(b['files'],['a','b']):f['publisher_md5']=h
  chosen,total,_=prepare.select_bundles([a,b],100)
  self.assertEqual(len(chosen),1);self.assertEqual(total,40)
 def test_manifest_rejects_orphan_and_traversal(self):
  a=payload('SRR000000_1.fastq.gz',10)
  m=dict(additional_byte_ceiling=100,selected_new_payload_bytes=10,files=[a])
  with self.assertRaisesRegex(ValueError,'Incomplete paired'):download.validate_manifest(m,Path('/tmp/data'))
  a['relative_path']='../old_collection/file'
  with self.assertRaisesRegex(ValueError,'Unsafe destination'):download.validate_manifest(m,Path('/tmp/data'))
 def test_only_supported_repository_urls(self):
  with self.assertRaises(ValueError):common.safe_url('https://example.org/reads.fastq.gz',raw=True)
  with self.assertRaises(ValueError):common.safe_url('https://ftp.sra.ebi.ac.uk/vol1/../secret.fastq.gz',raw=True)
 def test_archived_reuse_has_zero_new_download_charge(self):
  with tempfile.TemporaryDirectory() as tmp:
   archive=Path(tmp)/'old.7z';archive.write_bytes(b'oldarchive')
   row=dict(url='u',destination=str(Path(tmp)/'old.txt'),status='archived',bytes=1000,sha256='sourcehash')
   a=dict(state='verified',archive_path=str(archive),archive_bytes=10,member='old.txt',archive_sha256='archivehash')
   identity=prepare.existing_identity(row,{'u':a})
   self.assertEqual(identity['source_bytes'],1000);self.assertEqual(identity['archive_path'],str(archive))
   self.assertEqual(archive.read_bytes(),b'oldarchive')

class Integrity(unittest.TestCase):
 def setUp(self):
  self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
  self.oldbase=download.BASE;download.BASE=self.root
  self.exe=shutil.which('7z') or shutil.which('7zz')
  if not self.exe:self.skipTest('7-Zip absent')
 def tearDown(self):download.BASE=self.oldbase;self.temp.cleanup()
 def verifier(self,data,md5=None):
  f=payload('SRR000000_1.fastq.gz',len(data),md5 or hashlib.md5(data).hexdigest())
  p=self.root/f['relative_path'];p.parent.mkdir(parents=True,exist_ok=True);p=Path(str(p)+'.part');p.write_bytes(data)
  v=download.PayloadVerifier(dict(files=[f]),self.root,self.exe)
  return v,p
 def test_valid_gzip_verified_before_publish(self):
  data=gzip.compress(b'@read\nACGT\n+\nIIII\n',mtime=0);v,p=self.verifier(data)
  self.assertEqual(v(p),hashlib.sha256(data).hexdigest())
  receipt=json.loads(next((self.root/'integrity').glob('*.json')).read_text())
  self.assertTrue(receipt['publisher_md5_verified']);self.assertTrue(receipt['compressed_container_verified_with_7zip'])
  self.assertTrue(p.exists());self.assertFalse(Path(str(p).removesuffix('.part')).exists())
 def test_checksum_mismatch_rejected(self):
  v,p=self.verifier(gzip.compress(b'reads'),md5='0'*32)
  with self.assertRaisesRegex(ValueError,'MD5 mismatch'):v(p)
  self.assertEqual(list((self.root/'integrity').glob('*.json')),[])
 def test_damaged_archive_rejected_even_if_md5_matches(self):
  data=gzip.compress(b'reads'*100)[:-5];v,p=self.verifier(data)
  with self.assertRaisesRegex(ValueError,'7-Zip integrity failure'):v(p)
 def test_stop_preserves_partial(self):
  v,p=self.verifier(gzip.compress(b'reads'));v.stop.set()
  with self.assertRaises(InterruptedError):v(p)
  self.assertTrue(p.exists())

class DownloadIntegration(unittest.TestCase):
 def test_corruption_cleanup_and_lossless_archive_preserve_old_data(self):
  exe=shutil.which('7z') or shutil.which('7zz')
  if not exe:self.skipTest('7-Zip absent')
  core=download.core
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);raw=root/'new';raw.mkdir()
   old=root/'existing_collection.txt';old.write_bytes(b'keep original')
   args=SimpleNamespace(max_bytes=1000000,raw_dir=raw,workers=1,reserve_free_bytes=0,
    unknown_file_reservation=100000,series_file=None,clean_failed=True,archive_7z=True,
    archive_threads=1,archive_level=1,archive_min_bytes=0,archive_min_saving=.05,archive_limit=None,restore_archive=None)
   with patch.multiple(core,BASE=root,ROOT=root,RAW=raw,DB=root/'collection.sqlite',STOP=threading.Event(),STORAGE=None), patch.object(download,'BASE',root):
    core.initialize(args)
    body=gzip.compress(b'reads'*100)
    f=payload('SRR000000_1.fastq.gz',len(body),'0'*32)
    target=raw/f['relative_path']
    with core.connect() as db:
     db.execute('INSERT INTO files VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
      (f['url'],'GSE1','GSM1','fixture','{}','Bisulfite-Seq',0,str(target),len(body),0,'queued',None,None,None,None,'',None))
    core.STORAGE=core.Storage(core,args)
    verifier=download.PayloadVerifier(dict(files=[f]),raw,exe)
    with patch.object(core,'remote_info',return_value=(len(body),None,None)), patch.object(core,'request',side_effect=lambda *a,**k:io.BytesIO(body)), patch.object(core,'sha',side_effect=verifier):
     row=core.claim(args);core.download_one(row,args)
    with core.connect() as db:r=dict(db.execute('SELECT * FROM files').fetchone())
    self.assertEqual(r['status'],'download_failed');self.assertEqual(r['reserved_bytes'],0)
    self.assertFalse(target.exists());self.assertFalse(Path(str(target)+'.part').exists())
    self.assertEqual(old.read_bytes(),b'keep original')
    # A new text matrix can be compacted only after exact round-trip verification.
    source=raw/'matrix.tsv';source.write_bytes(b'chr1\t100\t0.5\n'*20000)
    size=source.stat().st_size;digest=common.sha(source);url='matrix'
    with core.connect() as db:
     db.execute('INSERT INTO files VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
      (url,'GSE1','GSM1','matrix','{}','CpG',0,str(source),size,size,'downloaded',size,digest,None,None,'',None))
     row=dict(db.execute('SELECT * FROM files WHERE url=?',(url,)).fetchone())
    self.assertTrue(core.STORAGE.archive_one(row))
    with core.connect() as db:
     r=dict(db.execute('SELECT * FROM files WHERE url=?',(url,)).fetchone())
     a=dict(db.execute('SELECT * FROM archives WHERE url=?',(url,)).fetchone())
    self.assertEqual(r['status'],'archived');self.assertEqual(r['reserved_bytes'],size)
    self.assertEqual(a['state'],'verified')
    self.assertFalse(source.exists());self.assertTrue(Path(a['archive_path']).exists())
    core.STORAGE.restore(str(source))
    self.assertEqual(common.sha(source),digest);self.assertEqual(old.read_bytes(),b'keep original')

if __name__=='__main__':unittest.main()
