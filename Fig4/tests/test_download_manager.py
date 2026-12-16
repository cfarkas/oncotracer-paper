import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import collection_recovery as recovery
import methylome_download_manager as manager

class RecoveryTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
  def connect():
   c=sqlite3.connect(self.root/'test.sqlite');c.row_factory=sqlite3.Row;return c
  self.core=SimpleNamespace(BASE=self.root,connect=connect,write_json=manager.write)
  with connect() as c:
   c.execute('CREATE TABLE files(url TEXT PRIMARY KEY,accession TEXT,status TEXT,error TEXT,expected_bytes INTEGER,priority INTEGER)')
   c.executemany('INSERT INTO files VALUES(?,?,?,?,?,?)',[
    ('https://example.org/failed.gz','GSE1','source_unavailable','HTTP 403',20,0),
    ('https://example.org/complete.gz','GSE1','downloaded','',20,0)])
  self.manifest={'files':[dict(url=u,expected_bytes=20,publisher_md5='',kind='GEO_processed',bundle='GSE1') for u in ['https://example.org/failed.gz','https://example.org/complete.gz']]}
 def tearDown(self):self.tmp.cleanup()
 def statuses(self):
  with self.core.connect() as c:return dict(c.execute('SELECT url,status FROM files'))
 def test_reconfirmed_source_requeues_only_failed_row_and_retains_completed_row(self):
  with patch.object(recovery,'probe_public_file',return_value={'available':True,'remote_bytes':20}):
   report=recovery.retry_failed_files(self.core,self.manifest)
  self.assertEqual(report['requeued_files'],1)
  self.assertEqual(self.statuses()['https://example.org/failed.gz'],'queued')
  self.assertEqual(self.statuses()['https://example.org/complete.gz'],'downloaded')
 def test_unavailable_source_remains_recorded_and_backs_off_without_repeated_requests(self):
  with patch.object(recovery,'probe_public_file',return_value={'available':False,'reason':'HTTP 403'}) as probe:
   first=recovery.retry_failed_files(self.core,self.manifest)
   second=recovery.retry_failed_files(self.core,self.manifest)
  self.assertEqual(first['requeued_files'],0);self.assertEqual(second['reviewed_files'],0)
  self.assertEqual(probe.call_count,1)
  self.assertEqual(self.statuses()['https://example.org/failed.gz'],'source_unavailable')
 def test_changed_publisher_checksum_cannot_be_silently_adopted(self):
  self.manifest['files'][0].update(kind='ENA_FASTQ',bundle='SRR123456',publisher_md5='a'*32)
  with patch.object(recovery,'current_ena_run',return_value={'files':{'https://example.org/failed.gz':{'md5':'b'*32,'bytes':20}}}),patch.object(recovery,'probe_public_file') as probe:
   report=recovery.retry_failed_files(self.core,self.manifest)
  self.assertEqual(report['records'][0]['decision'],'held_for_source_review')
  probe.assert_not_called();self.assertEqual(self.manifest['files'][0]['publisher_md5'],'a'*32)
 def test_reconfirmed_public_fastq_can_retry_when_small_range_probe_is_rejected(self):
  self.manifest['files'][0].update(kind='ENA_FASTQ',bundle='SRR123456',publisher_md5='a'*32)
  with self.core.connect() as c:c.execute("UPDATE files SET status='download_failed',error='Integrity failure: MD5 mismatch' WHERE status='source_unavailable'")
  with patch.object(recovery,'current_ena_run',return_value={'files':{'https://example.org/failed.gz':{'md5':'a'*32,'bytes':20}}}),patch.object(recovery,'probe_public_file',return_value={'available':False,'reason':'HTTP 403'}):
   report=recovery.retry_failed_files(self.core,self.manifest)
  self.assertEqual(report['requeued_files'],1)
  self.assertEqual(report['records'][0]['publisher_identity']['md5'],'a'*32)

 def test_live_http_success_after_aria2_failure_selects_checked_fallback(self):
  with self.core.connect() as c:c.execute("UPDATE files SET error='aria2 exit 22; HTTP 403' WHERE status='source_unavailable'")
  with patch.object(recovery,'probe_public_file',return_value={'available':True,'remote_bytes':20}):recovery.retry_failed_files(self.core,self.manifest)
  with self.core.connect() as c:
   self.assertEqual(c.execute('SELECT engine FROM transfer_overrides').fetchone()[0],'range')
 def test_changed_size_probe_never_requeues_old_identity(self):
  with patch.object(recovery,'probe_public_file',return_value={'available':False,'reason':'Remote size differs from frozen manifest','remote_bytes':21}):
   report=recovery.retry_failed_files(self.core,self.manifest)
  self.assertEqual(report['requeued_files'],0)
 def test_legacy_tls_interruption_retries_without_requeuing_disk_errors(self):
  url='https://ftp.sra.ebi.ac.uk/vol1/fastq/SRR123456/reads_1.fastq.gz'
  with self.core.connect() as db:
   db.execute("UPDATE files SET url=?,status='local_error',error='[SYS] unknown error (_ssl.c:2570)' WHERE status='source_unavailable'",(url,))
  self.manifest['files'][0].update(url=url,kind='ENA_FASTQ',bundle='SRR123456',publisher_md5='a'*32)
  with patch.object(recovery,'current_ena_run',side_effect=TimeoutError('metadata timeout')),patch.object(recovery,'probe_public_file') as probe:
   report=recovery.retry_failed_files(self.core,self.manifest)
   self.assertEqual(report['requeued_files'],1);probe.assert_not_called()
  with self.core.connect() as db:
   db.execute("UPDATE files SET status='local_error',error='No space left on device' WHERE url=?",(url,))
   manager.reset_retries(db)
  with patch.object(recovery,'current_ena_run',return_value={'files':{url:{'md5':'a'*32,'bytes':20}}}),patch.object(recovery,'probe_public_file',return_value={'available':True}):
   report=recovery.retry_failed_files(self.core,self.manifest)
  self.assertEqual(self.statuses()[url],'local_error')
  self.assertEqual(report['records'][0]['decision'],'held_for_local_review')

 def test_manual_retry_makes_pending_transfer_and_source_due_without_touching_verified(self):
  with self.core.connect() as db:
   db.executescript('CREATE TABLE source_retry_schedule(url TEXT,next_retry REAL); CREATE TABLE transfer_retry_state(url TEXT,retry_at REAL);')
   db.execute("INSERT INTO files VALUES('transferring','GSE2','retry_wait','network',20,0)")
   db.execute("INSERT INTO source_retry_schedule SELECT url,12345 FROM files")
   db.execute("INSERT INTO transfer_retry_state SELECT url,12345 FROM files")
   manager.reset_retries(db)
   self.assertEqual(dict(db.execute('SELECT * FROM source_retry_schedule'))['https://example.org/failed.gz'],0)
   self.assertEqual(dict(db.execute('SELECT * FROM source_retry_schedule'))['https://example.org/complete.gz'],12345)
   self.assertEqual(dict(db.execute('SELECT * FROM transfer_retry_state'))['transferring'],0)

 def test_reused_pid_or_another_collection_is_not_a_signal_target(self):
  script=str(manager.COLLECTIONS['brain']['script'])
  self.assertTrue(manager.command_matches('brain',['python3',script,'--collection','brain']))
  self.assertFalse(manager.command_matches('brain',['python3',script,'--collection','normal_blood']))
  self.assertFalse(manager.command_matches('brain',['python3','other.py',script+'-backup','--collection','brain']))

if __name__=='__main__':unittest.main()
