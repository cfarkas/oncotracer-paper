import gzip
import hashlib
import http.server
import json
import os
import re
import shutil
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import test_resumable_transfer as fixtures
from aria2_transfer import Aria2Transfer, aria2_command, PROGRESS
from resumable_transfer import partial_bytes, partial_reservation, state_path, control_path


class Aria2Tests(unittest.TestCase):
    fixture=fixtures.ResumptionTests.fixture
    state=fixtures.ResumptionTests.state

    def transfer(self,f,connections=4):
        return Aria2Transfer(f.core,f.transfer.policy,dict(files=[f.f]),connections=connections,timeout=10,chunk_retries=2)

    def test_partial_progress_is_received_bytes_not_sparse_size(self):
        with self.fixture() as f:
            f.part.write_bytes(b'\0'*len(f.body))
            state_path(f.part).write_text(json.dumps(dict(completed_bytes=7)))
            row=self.state(f)
            self.assertEqual(partial_bytes(row),7)
            self.assertEqual(partial_reservation(row),len(f.body))
            state_path(f.part).unlink();control_path(f.part).touch()
            self.assertEqual(partial_bytes(row),0)

    def test_range_backend_refuses_segmented_prefix_and_retains_it(self):
        with self.fixture() as f:
            f.part.write_bytes(b'\0'*len(f.body));control_path(f.part).touch()
            f.transfer.download_one(f.transfer.claim())
            self.assertEqual(self.state(f)['status'],'source_changed')
            self.assertTrue(f.part.exists());self.assertTrue(control_path(f.part).exists())
            self.assertFalse(f.target.exists())

    def test_lost_control_state_cannot_be_resumed_sequentially(self):
        with self.fixture() as f:
            f.part.write_bytes(b'\0'*len(f.body))
            t=self.transfer(f);t.save_state(self.state(f),f.part,7,'active')
            t.download_one(t.claim())
            self.assertEqual(self.state(f)['status'],'source_changed')
            self.assertTrue(f.part.exists());self.assertFalse(f.target.exists())

    def test_integrity_rejection_cleans_only_corrupt_file_and_segment_state(self):
        with self.fixture() as f:
            f.part.write_bytes(b'X'*len(f.body));control_path(f.part).touch()
            t=self.transfer(f);t.save_state(self.state(f),f.part,len(f.body),'transferred')
            with patch.object(t,'fetch',return_value=len(f.body)):t.download_one(t.claim())
            self.assertEqual(self.state(f)['status'],'download_failed')
            self.assertFalse(f.part.exists());self.assertFalse(control_path(f.part).exists())
            self.assertFalse(state_path(f.part).exists());self.assertEqual(f.original.read_bytes(),b'preserve')

    def test_verified_aria2_success_retains_full_budget_and_clears_sidecars(self):
        with self.fixture() as f:
            f.part.write_bytes(f.body)
            t=self.transfer(f);t.save_state(self.state(f),f.part,len(f.body),'transferred')
            t.download_one(t.claim())
            self.assertEqual(self.state(f)['status'],'downloaded')
            self.assertEqual(self.state(f)['reserved_bytes'],len(f.body))
            self.assertEqual(f.target.read_bytes(),f.body);self.assertFalse(state_path(f.part).exists())

    def test_network_deferral_keeps_control_and_full_segmented_reservation(self):
        with self.fixture() as f:
            f.part.write_bytes(b'\0'*len(f.body));control_path(f.part).touch()
            t=self.transfer(f);t.save_state(self.state(f),f.part,7,'active')
            from resumable_transfer import RetryableTransferError
            with patch.object(t,'fetch',side_effect=RetryableTransferError('timeout')):t.download_one(t.claim())
            self.assertEqual(self.state(f)['status'],'retry_wait')
            self.assertEqual(self.state(f)['reserved_bytes'],len(f.body))
            self.assertEqual(partial_bytes(self.state(f)),7)
            self.assertTrue(control_path(f.part).exists())

    def test_source_without_publisher_checksum_keeps_range_backend(self):
        with self.fixture() as f:
            f.f['publisher_md5']=''
            t=self.transfer(f)
            with patch('aria2_transfer.aria2_command',side_effect=AssertionError('Do not segment unchecked source')),patch.object(f.core,'request',side_effect=f.response):
                t.download_one(t.claim())
            self.assertEqual(self.state(f)['status'],'downloaded')
            self.assertEqual(f.target.read_bytes(),f.body)

    def test_spawn_failure_keeps_old_contiguous_prefix_without_false_segment_marker(self):
        with self.fixture() as f:
            f.part.write_bytes(f.body[:7]);t=self.transfer(f)
            with patch('aria2_transfer.subprocess.Popen',side_effect=FileNotFoundError('aria2 missing')):
                t.download_one(t.claim())
            self.assertEqual(self.state(f)['status'],'local_error')
            self.assertEqual(f.part.read_bytes(),f.body[:7])
            self.assertFalse(state_path(f.part).exists());self.assertFalse(f.target.exists())

    def test_transport_configuration_and_exact_byte_progress(self):
        cmd=aria2_command('/usr/bin/aria2c','https://example.org/read.gz',Path('/tmp/test/read.gz.part'),4)
        for arg in ['--split=4','--max-connection-per-server=4','--always-resume=true','--check-certificate=true','--file-allocation=none','--allow-overwrite=false','--lowest-speed-limit=0']:
            self.assertIn(arg,cmd)
        self.assertEqual(PROGRESS.search('[#abc123 100B/200B(50%) CN:4 DL:99B]').groups(),('100','200'))
        self.assertEqual(PROGRESS.search('[#abc123 100/200(50%) CN:4 DL:99]').groups(),('100','200'))

    def test_publisher_checksum_is_passed_to_native_transport(self):
        digest='a'*32
        cmd=aria2_command('aria2c','https://example.org/a.gz',Path('/tmp/a.part'),expected_md5=digest)
        self.assertIn('--check-integrity=true',cmd)
        self.assertIn('--checksum=md5='+digest,cmd)
        self.assertIn('--check-certificate=true',cmd)

    @unittest.skipUnless(shutil.which('aria2c'),'aria2c not installed')
    def test_native_http_403_is_held_for_public_recheck_without_a_hot_retry_loop(self):
        with self.fixture() as f:
            class Handler(http.server.BaseHTTPRequestHandler):
                def log_message(self,*args):pass
                def do_GET(self):
                    self.send_response(403);self.send_header('Content-Length','0');self.end_headers()
            server=http.server.ThreadingHTTPServer(('127.0.0.1',0),Handler)
            thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
            try:
                url=f'http://127.0.0.1:{server.server_port}/data.gz'
                with f.core.connect() as db:db.execute('UPDATE files SET url=?',(url,))
                f.url=url;f.f['url']=url
                transfer=self.transfer(f,connections=1)
                transfer.download_one(transfer.claim())
                self.assertEqual(self.state(f)['status'],'source_unavailable')
                self.assertIn('HTTP 403',self.state(f)['error'])
                self.assertFalse(transfer.waiting())
                self.assertFalse(f.target.exists())
            finally:server.shutdown();server.server_close();thread.join()

    @unittest.skipUnless(shutil.which('aria2c'),'aria2c not installed')
    def test_native_checksum_failure_is_rejected_and_corrupt_partial_removed(self):
        with self.fixture() as f:
            body=f.body
            class Handler(http.server.BaseHTTPRequestHandler):
                def log_message(self,*args):pass
                def do_GET(self):
                    self.send_response(200);self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
            server=http.server.ThreadingHTTPServer(('127.0.0.1',0),Handler)
            thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
            try:
                url=f'http://127.0.0.1:{server.server_port}/data.gz'
                with f.core.connect() as db:db.execute('UPDATE files SET url=?',(url,))
                f.url=url;f.f.update(url=url,publisher_md5='a'*32)
                transfer=self.transfer(f,connections=1);transfer.download_one(transfer.claim())
                self.assertEqual(self.state(f)['status'],'download_failed')
                self.assertFalse(f.target.exists());self.assertFalse(f.part.exists())
                self.assertFalse(control_path(f.part).exists())
            finally:server.shutdown();server.server_close();thread.join()

    @unittest.skipUnless(shutil.which('aria2c'),'aria2c not installed')
    def test_native_aria2_interrupt_resume_multiple_connections_and_md5(self):
        with self.fixture() as f:
            body=gzip.compress(os.urandom(8*1024**2),compresslevel=1,mtime=0)
            delay=[.15];ranges=[]
            class Handler(http.server.BaseHTTPRequestHandler):
                def log_message(self,*args):pass
                def do_GET(self):
                    start,end=0,len(body)-1
                    r=self.headers.get('Range')
                    if r:
                        m=re.fullmatch(r'bytes=(\d+)-(\d*)',r);start=int(m[1]);end=int(m[2]) if m[2] else end
                        end=min(end,len(body)-1);ranges.append((start,end))
                    self.send_response(206 if r else 200)
                    self.send_header('Content-Length',str(end-start+1));self.send_header('Accept-Ranges','bytes')
                    if r:self.send_header('Content-Range',f'bytes {start}-{end}/{len(body)}')
                    self.end_headers()
                    try:
                        for a in range(start,end+1,65536):
                            self.wfile.write(body[a:min(a+65536,end+1)]);self.wfile.flush();time.sleep(delay[0])
                    except (BrokenPipeError,ConnectionResetError):pass
            server=http.server.ThreadingHTTPServer(('127.0.0.1',0),Handler)
            thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
            try:
                url=f'http://127.0.0.1:{server.server_port}/reads.fastq.gz'
                with f.core.connect() as db:
                    db.execute('UPDATE files SET url=?,expected_bytes=?',(url,len(body)))
                f.url=url;f.f.update(url=url,expected_bytes=len(body),publisher_md5=hashlib.md5(body).hexdigest())
                f.transfer.policy.max_bytes=len(body)
                f.part.write_bytes(body[:123456])  # Import an existing sequential prefix.
                f.core.STOP=threading.Event()
                # The fixture verifier has the old event; neither should stop the restart verification.
                t=self.transfer(f);timer=threading.Timer(1.3,f.core.STOP.set);timer.start()
                try:t.download_one(t.claim())
                finally:timer.cancel();timer.join()
                self.assertEqual(self.state(f)['status'],'queued')
                self.assertTrue(control_path(f.part).exists());self.assertTrue(state_path(f.part).exists())
                self.assertLess(partial_bytes(self.state(f)),len(body))
                self.assertFalse(f.target.exists());self.assertTrue(ranges)
                # Saved segments survive restart; no range fallback or full-size shortcut.
                delay[0]=0;f.core.STOP.clear()
                t.download_one(t.claim())
                self.assertEqual(self.state(f)['status'],'downloaded')
                self.assertEqual(hashlib.md5(f.target.read_bytes()).hexdigest(),f.f['publisher_md5'])
                self.assertFalse(control_path(f.part).exists());self.assertFalse(state_path(f.part).exists())
                self.assertEqual(f.original.read_bytes(),b'preserve')
            finally:server.shutdown();server.server_close();thread.join()


if __name__=='__main__':unittest.main()
