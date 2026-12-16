import contextlib
import gzip
import hashlib
import importlib
import io
import re
import shutil
import sys
import ssl
import tarfile
import tempfile
import threading
import unittest
import urllib.error
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
download=importlib.import_module('02_download_malignant_collection')
from resumable_transfer import ResumableTransfer, check_prefix, CorruptPayload, RangeUnsupported


class FastEvent(threading.Event):
    def wait(self,timeout=None):
        return self.is_set()


class Response(io.BytesIO):
    def __init__(self,data,start,end,total,status=206):
        super().__init__(data)
        self.status=status
        self.headers={'Content-Range':f'bytes {start}-{end}/{total}','ETag':'"fixed-source"'}


class ResumptionTests(unittest.TestCase):
    @contextlib.contextmanager
    def fixture(self):
        exe=shutil.which('7z') or shutil.which('7zz')
        if not exe:self.skipTest('7-Zip absent')
        core=download.core
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);raw=root/'new';raw.mkdir()
            args=SimpleNamespace(max_bytes=1000000,raw_dir=raw,workers=1,reserve_free_bytes=0,
                unknown_file_reservation=100000,series_file=None,clean_failed=True,archive_7z=True,
                archive_threads=1,archive_level=1,archive_min_bytes=0,archive_min_saving=.05,archive_limit=None,restore_archive=None)
            body=gzip.compress(b'@read\nACGTTGCA\n+\nIIIIIIII\n',mtime=0)
            url='https://ftp.sra.ebi.ac.uk/vol1/test/reads.fastq.gz'
            target=raw/'reads.fastq.gz'
            f=dict(url=url,relative_path=target.name,expected_bytes=len(body),publisher_md5=hashlib.md5(body).hexdigest())
            original=root/'existing_reference';original.write_bytes(b'preserve')
            with patch.multiple(core,BASE=root,ROOT=root,RAW=raw,DB=root/'collection.sqlite',STOP=FastEvent(),STORAGE=None),patch.object(download,'BASE',root):
                core.initialize(args)
                with core.connect() as db:
                    db.execute('INSERT INTO files VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                        (url,'GSE1','GSM1','fixture','{}','Bisulfite-Seq',0,str(target),len(body),0,'queued',None,None,None,None,'',None))
                core.STORAGE=core.Storage(core,args)
                verifier=download.PayloadVerifier(dict(files=[f]),raw,exe,core.STOP)
                transfer=ResumableTransfer(core,args,chunk_bytes=7,chunk_retries=2,retry_wait=1)
                def response(request_url,headers=None,**kwargs):
                    a,b=map(int,re.fullmatch(r'bytes=(\d+)-(\d+)',headers['Range']).groups())
                    return Response(body[a:b+1],a,b,len(body))
                with patch.object(core,'sha',side_effect=verifier):
                    yield SimpleNamespace(core=core,transfer=transfer,body=body,url=url,target=target,part=Path(str(target)+'.part'),response=response,f=f,original=original)

    def state(self,f):
        with f.core.connect() as db:return dict(db.execute('SELECT * FROM files WHERE url=?',(f.url,)).fetchone())

    def test_timeout_retains_prefix_and_automatic_retry_resumes_exact_offset(self):
        with self.fixture() as f:
            offsets=[]
            def interrupted(url,headers=None,**kw):
                a=int(re.search(r'bytes=(\d+)-',headers['Range'])[1]);offsets.append(a)
                if a>=7:raise TimeoutError('simulated timeout')
                return f.response(url,headers,**kw)
            with patch.object(f.core,'request',side_effect=interrupted):f.transfer.download_one(f.transfer.claim())
            self.assertEqual(f.part.read_bytes(),f.body[:7])
            self.assertEqual(self.state(f)['status'],'retry_wait')
            self.assertEqual(self.state(f)['reserved_bytes'],7)
            self.assertFalse(f.target.exists());self.assertTrue(f.transfer.waiting())
            self.assertEqual(offsets,[0,7,7])
            with f.core.connect() as db:
                self.assertEqual(db.execute('SELECT count(*) FROM cleanup_events').fetchone()[0],0)
                db.execute('UPDATE transfer_retry_state SET retry_at=0')
            resumed=[]
            def recovered(url,headers=None,**kw):
                resumed.append(int(re.search(r'bytes=(\d+)-',headers['Range'])[1]))
                return f.response(url,headers,**kw)
            with patch.object(f.core,'request',side_effect=recovered):f.transfer.download_one(f.transfer.claim())
            self.assertEqual(resumed[0],7);self.assertNotIn(0,resumed)
            self.assertEqual(f.target.read_bytes(),f.body)
            self.assertEqual(self.state(f)['status'],'downloaded')
            self.assertEqual(self.state(f)['reserved_bytes'],len(f.body))
            self.assertEqual(f.original.read_bytes(),b'preserve')

    def test_truncated_chunk_is_never_appended_and_retry_can_recover(self):
        with self.fixture() as f:
            calls=[]
            def sometimes_truncated(url,headers=None,**kw):
                a,b=map(int,re.fullmatch(r'bytes=(\d+)-(\d+)',headers['Range']).groups())
                calls.append(a)
                if a==7 and calls.count(7)==1:return Response(f.body[a:b],a,b,len(f.body))
                return f.response(url,headers,**kw)
            with patch.object(f.core,'request',side_effect=sometimes_truncated):f.transfer.download_one(f.transfer.claim())
            self.assertEqual(calls.count(7),2)
            self.assertEqual(f.target.read_bytes(),f.body)
            self.assertEqual(self.state(f)['status'],'downloaded')

    def test_bounded_403_falls_back_to_verified_canonical_full_get(self):
        with self.fixture() as f:
            urls=[]
            def source(url,headers=None,**kw):
                urls.append(url)
                if '?' in url:raise urllib.error.HTTPError(url,403,'bounded request rejected',{},None)
                response=Response(f.body,0,len(f.body)-1,len(f.body),status=200)
                response.headers['Content-Length']=str(len(f.body))
                return response
            with patch.object(f.core,'request',side_effect=source):f.transfer.download_one(f.transfer.claim())
            self.assertEqual(f.target.read_bytes(),f.body)
            self.assertEqual(self.state(f)['status'],'downloaded')
            self.assertEqual(urls[-1],f.url)

    def test_stream_server_ignoring_resume_restarts_instead_of_appending_duplicate_prefix(self):
        with self.fixture() as f:
            f.part.write_bytes(f.body[:7]);headers_seen=[]
            def source(url,headers=None,**kw):
                headers_seen.append(headers)
                response=Response(f.body,0,len(f.body)-1,len(f.body),status=200)
                response.headers['Content-Length']=str(len(f.body))
                return response
            with patch.object(f.core,'request',side_effect=source):
                size=f.transfer.fetch_stream(self.state(f),f.part,len(f.body))
            self.assertEqual(headers_seen[0]['Range'],'bytes=7-')
            self.assertEqual(size,len(f.body));self.assertEqual(f.part.read_bytes(),f.body)

    def test_ignored_bounded_range_recovers_through_full_checked_download(self):
        with self.fixture() as f:
            f.part.write_bytes(f.body[:7])
            def source(url,headers=None,**kw):
                response=Response(f.body,0,len(f.body)-1,len(f.body),status=200)
                response.headers['Content-Length']=str(len(f.body))
                return response
            with patch.object(f.core,'request',side_effect=source):
                f.transfer.download_one(f.transfer.claim())
            self.assertEqual(f.target.read_bytes(),f.body)
            self.assertEqual(self.state(f)['status'],'downloaded')
            self.assertEqual(self.state(f)['sha256'],hashlib.sha256(f.body).hexdigest())

    def test_unavailable_source_preserves_an_existing_partial(self):
        with self.fixture() as f:
            f.part.write_bytes(f.body[:7])
            with patch.object(f.core,'request',side_effect=urllib.error.HTTPError(f.url,404,'missing',{},None)):
                f.transfer.download_one(f.transfer.claim())
            self.assertEqual(f.part.read_bytes(),f.body[:7])
            self.assertEqual(self.state(f)['status'],'source_unavailable')
            self.assertEqual(self.state(f)['reserved_bytes'],7)

    def test_changed_source_size_does_not_append_to_old_partial(self):
        with self.fixture() as f:
            f.part.write_bytes(f.body[:7])
            def changed(url,headers=None,**kw):return Response(b'changed',7,13,len(f.body)+1)
            with patch.object(f.core,'request',side_effect=changed):f.transfer.download_one(f.transfer.claim())
            self.assertEqual(f.part.read_bytes(),f.body[:7])
            self.assertEqual(self.state(f)['status'],'source_changed')

    def test_integrity_failure_still_removes_corrupt_partial(self):
        with self.fixture() as f:
            f.f['publisher_md5']='0'*32
            with patch.object(f.core,'request',side_effect=f.response):f.transfer.download_one(f.transfer.claim())
            self.assertEqual(self.state(f)['status'],'download_failed')
            self.assertFalse(f.target.exists());self.assertFalse(f.part.exists())
            self.assertEqual(self.state(f)['reserved_bytes'],0)
            self.assertEqual(f.original.read_bytes(),b'preserve')

    def test_interruption_retains_existing_partial_without_publishing(self):
        with self.fixture() as f:
            f.part.write_bytes(f.body[:7]);f.core.STOP.set()
            f.transfer.download_one(f.transfer.claim())
            self.assertEqual(self.state(f)['status'],'queued')
            self.assertEqual(f.part.read_bytes(),f.body[:7]);self.assertFalse(f.target.exists())

    def test_tar_named_gzip_accepts_only_a_valid_tar_header(self):
        header=tarfile.TarInfo('allc_HPC-adult-Astro.tsv.gz').tobuf(format=tarfile.USTAR_FORMAT)
        name=Path('counts.tar.gz.part')
        check_prefix(name,header)
        with self.assertRaises(CorruptPayload):check_prefix(name,b'<html>'+header)
        with self.assertRaises(CorruptPayload):check_prefix(name,b'X'+header[1:])
        with self.assertRaises(CorruptPayload):check_prefix(Path('reads.fastq.gz.part'),header)

    def test_stream_tls_error_is_retryable_and_keeps_the_partial(self):
        with self.fixture() as f:
            f.part.write_bytes(f.body[:7])
            with patch.object(f.transfer,'_fetch_chunk',side_effect=RangeUnsupported()),patch.object(f.core,'request',side_effect=ssl.SSLError('broken TLS connection')):
                f.transfer.download_one(f.transfer.claim())
            self.assertEqual(self.state(f)['status'],'retry_wait');self.assertEqual(f.part.read_bytes(),f.body[:7])

    def test_full_stream_does_not_overwrite_a_different_retained_prefix(self):
        with self.fixture() as f:
            f.part.write_bytes(b'x'*7)
            response=Response(f.body,0,len(f.body)-1,len(f.body),status=200)
            with patch.object(f.transfer,'_fetch_chunk',side_effect=RangeUnsupported()),patch.object(f.core,'request',return_value=response):
                f.transfer.download_one(f.transfer.claim())
            self.assertEqual(self.state(f)['status'],'source_changed');self.assertEqual(f.part.read_bytes(),b'x'*7)

    def test_restart_claim_prefers_in_progress_partial(self):
        with self.fixture() as f:
            with f.core.connect() as db:
                db.execute('UPDATE files SET priority=100,reserved_bytes=7 WHERE url=?',(f.url,))
                db.execute('INSERT INTO files SELECT ?,accession,sample,title,annotations,assay,0,?,expected_bytes,0,\'queued\',NULL,NULL,NULL,NULL,\'\',NULL FROM files LIMIT 1',
                    (f.url+'other',str(f.target)+'other'))
            self.assertEqual(f.transfer.claim()['url'],f.url)

if __name__=='__main__':unittest.main()
