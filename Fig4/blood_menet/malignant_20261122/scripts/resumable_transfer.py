"""Bounded range retries: network interruptions retain complete chunks for resume."""
import hashlib
import http.client
import json
import os
import re
import shutil
import ssl
import tarfile
import time
import urllib.error
import urllib.parse
from pathlib import Path


class RetryableTransferError(Exception):
    pass


class RangeUnsupported(Exception):
    pass


class SourceUnavailable(Exception):
    pass


class SourceChanged(Exception):
    pass


class CorruptPayload(Exception):
    pass


def check_prefix(part, data):
    if data.lstrip().lower().startswith((b'<html', b'<!doctype')):
        raise CorruptPayload('HTML response is not methylation data')
    if not part.name.endswith('.gz.part') or data.startswith(b'\x1f\x8b'):
        return
    # GEO lists some .tar.gz objects as TAR. Verify the tar header checksum;
    # the full archive still needs the manifest size and the 7-Zip integrity test.
    if part.name.endswith('.tar.gz.part') and len(data) >= 512 and data[257:262] == b'ustar':
        try:
            header = tarfile.TarInfo.frombuf(data[:512], 'utf-8', 'surrogateescape')
            if header.name:
                return
        except tarfile.HeaderError:
            pass
    raise CorruptPayload('Invalid gzip or tar signature')


def state_path(part):
    return Path(str(part)+'.aria2-state.json')


def control_path(part):
    return Path(str(part)+'.aria2')


def partial_bytes(row):
    """Useful received bytes, never apparent size of a sparse aria2 file."""
    part=Path(row['destination']+'.part')
    if not part.exists():return 0
    if state_path(part).exists():
        try:
            data=json.loads(state_path(part).read_text())
            return max(0,min(int(data['completed_bytes']),int(row['expected_bytes'])))
        except (OSError,ValueError,KeyError,TypeError):return 0
    if control_path(part).exists():return 0  # Unknown segment map; conservative.
    return part.stat().st_size


def partial_reservation(row):
    part=Path(row['destination']+'.part')
    if part.exists() and (state_path(part).exists() or control_path(part).exists()):
        return row['expected_bytes']  # Reserve full segmented output, including holes.
    return partial_bytes(row)


def clear_segment_state(part):
    # Called only after successful validation/publication or corrupt-payload cleanup.
    for path in (control_path(part),state_path(part)):
        path.unlink(missing_ok=True)


class ResumableTransfer:
    def __init__(self, core, policy, chunk_bytes=4*1024**2, chunk_retries=12,
                 timeout=120, retry_wait=30):
        self.c, self.policy = core, policy
        self.chunk_bytes, self.chunk_retries = chunk_bytes, chunk_retries
        self.timeout, self.retry_wait = timeout, retry_wait
        self.minimum_chunk = min(256*1024, chunk_bytes)
        with self.c.connect() as db:
            db.executescript('''
                CREATE TABLE IF NOT EXISTS transfer_retry_state(
                  url TEXT PRIMARY KEY, retry_at REAL, deferrals INTEGER, error TEXT);
                CREATE TABLE IF NOT EXISTS transfer_events(
                  id INTEGER PRIMARY KEY AUTOINCREMENT, time TEXT, url TEXT,
                  event TEXT, offset INTEGER, requested_bytes INTEGER,
                  attempt INTEGER, error TEXT);
            ''')

    def event(self, url, event, offset, requested_bytes=0, attempt=0, error=''):
        with self.c.connect() as db:
            db.execute('INSERT INTO transfer_events(time,url,event,offset,requested_bytes,attempt,error) VALUES(?,?,?,?,?,?,?)',
                       (self.c.now(),url,event,offset,requested_bytes,attempt,str(error)[:1500]))

    def claim(self):
        with self.c.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            db.execute("UPDATE files SET status='queued' WHERE status='retry_wait' AND url IN (SELECT url FROM transfer_retry_state WHERE retry_at<=?)", (time.time(),))
            row = None
            if getattr(self.policy, 'balance_geo_allc', False):
                # Give GEO per-cell files and the original collection a worker each when both are queued.
                active = [r[0] for r in db.execute("""SELECT DISTINCT g.geo_url IS NOT NULL FROM files f
                           LEFT JOIN geo_allc_sources g ON g.geo_url=f.url WHERE f.status='downloading'""")]
                if len(active) == 1:
                    row = db.execute("""SELECT f.* FROM files f LEFT JOIN geo_allc_sources g ON g.geo_url=f.url
                        WHERE f.status='queued' AND (g.geo_url IS NOT NULL)=?
                        ORDER BY f.reserved_bytes>0 DESC,f.priority,f.url LIMIT 1""", (1-active[0],)).fetchone()
            if row is None:
                row = db.execute("SELECT * FROM files WHERE status='queued' ORDER BY CASE WHEN reserved_bytes>0 THEN 0 ELSE 1 END, priority,url LIMIT 1").fetchone()
            if row:
                db.execute("UPDATE files SET status='downloading' WHERE url=?", (row['url'],))
                return dict(row)
        return None

    def waiting(self):
        with self.c.connect() as db:
            return bool(db.execute("SELECT 1 FROM files WHERE status='retry_wait' LIMIT 1").fetchone())

    def defer(self, row, exc):
        part = Path(row['destination']+'.part')
        count = partial_bytes(row)
        with self.c.connect() as db:
            old = db.execute('SELECT deferrals FROM transfer_retry_state WHERE url=?', (row['url'],)).fetchone()
            n = (old[0] if old else 0)+1
            delay = min(300, self.retry_wait * 2**min(n-1,4))
            db.execute('INSERT OR REPLACE INTO transfer_retry_state VALUES(?,?,?,?)',
                       (row['url'],time.time()+delay,n,str(exc)[:1500]))
            db.execute("UPDATE files SET status='retry_wait',reserved_bytes=?,error=? WHERE url=?",
                       (partial_reservation(row),'Network retry scheduled; complete partial retained: '+str(exc)[:1300],row['url']))
        self.event(row['url'],'partial_retained_for_network_retry',count,error=exc)
        print('Retained partial for retry',Path(row['destination']).name,count,'bytes;',str(exc)[:150],flush=True)

    def _stopping(self):
        if self.c.STOP.is_set():
            raise InterruptedError('Stop requested; complete partial retained')

    def _fetch_chunk(self, url, start, end, total, etag=None, modified=None, attempt=0):
        query=urllib.parse.urlencode(dict(download=1,range_start=start,range_end=end,attempt=attempt))
        headers={'Range':f'bytes={start}-{end}','Accept-Encoding':'identity'}
        if etag and not etag.startswith('W/'):
            headers['If-Range']=etag
        elif modified:
            headers['If-Range']=modified
        try:
            with self.c.request(url if attempt == 0 else url+'?'+query,headers,timeout=self.timeout) as response:
                content_range=response.headers.get('Content-Range','')
                expected=f'bytes {start}-{end}/{total}'
                match=re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)',content_range)
                if match and int(match[3])!=total:
                    raise SourceChanged('Remote source size changed from frozen manifest')
                if response.status==200:
                    length=response.headers.get('Content-Length')
                    if length and int(length)!=total:
                        raise SourceChanged('Remote full-response size changed from frozen manifest')
                    raise RangeUnsupported('Server ignored the bounded range; use a checked streaming GET')
                if response.status!=206 or content_range!=expected:
                    raise RetryableTransferError('Server did not return the requested bounded range: '+content_range)
                for key, identity in [('ETag',etag),('Last-Modified',modified)]:
                    actual=response.headers.get(key)
                    if identity and actual and actual!=identity:
                        raise SourceChanged('Remote HTTP source identity changed: '+key)
                # No chunk reaches disk unless its range and length are exact.
                data=response.read(end-start+2)
                if len(data)!=end-start+1:
                    raise RetryableTransferError(f'Truncated range at {start}: {len(data)} of {end-start+1} bytes')
                return data, response.headers.get('ETag'), response.headers.get('Last-Modified')
        except urllib.error.HTTPError as exc:
            if exc.code in (400,401,403,404,410):
                raise SourceUnavailable(f'HTTP {exc.code}: source unavailable') from exc
            raise RetryableTransferError(str(exc)) from exc
        except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException, OSError) as exc:
            raise RetryableTransferError(str(exc)) from exc

    def fetch_stream(self, row, part, size):
        """Fallback to a canonical streaming GET when bounded requests are rejected."""
        if control_path(part).exists() or state_path(part).exists():
            raise SourceChanged('Streaming cannot reinterpret an aria2 segment map')
        start=part.stat().st_size if part.exists() else 0
        headers={'Accept-Encoding':'identity'}
        if start:
            headers['Range']=f'bytes={start}-'
            if row.get('etag') and not row['etag'].startswith('W/'):headers['If-Range']=row['etag']
            elif row.get('last_modified'):headers['If-Range']=row['last_modified']
        try:
            with self.c.request(row['url'],headers,timeout=self.timeout) as response:
                if response.status==206:
                    match=re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)',response.headers.get('Content-Range',''))
                    if not match or int(match[1])!=start or int(match[3])!=size:
                        raise SourceChanged('Streaming resume range differs from frozen source')
                    mode='ab'
                elif response.status==200:
                    length=response.headers.get('Content-Length')
                    if length and int(length)!=size:raise SourceChanged('Streaming source size changed')
                    mode='ab' if start else 'wb'
                else:raise RetryableTransferError('Unexpected streaming HTTP status '+str(response.status))
                for field,key in [('etag','ETag'),('last_modified','Last-Modified')]:
                    actual=response.headers.get(key)
                    if row.get(field) and actual and row[field]!=actual:
                        raise SourceChanged('Streaming source identity changed: '+key)
                if response.status == 200 and start:
                    # A server ignoring Range must reproduce the saved prefix before we append.
                    with part.open('rb') as local:
                        remaining = start
                        while remaining:
                            self._stopping()
                            block = response.read(min(1024**2, remaining))
                            if not block:
                                raise RetryableTransferError('Stream ended while confirming the saved prefix')
                            if block != local.read(len(block)):
                                raise SourceChanged('Streaming source differs from retained partial')
                            remaining -= len(block)
                self.c.finish(row['url'],etag=response.headers.get('ETag') or row.get('etag'),last_modified=response.headers.get('Last-Modified') or row.get('last_modified'))
                with part.open(mode) as output:
                    while True:
                        self._stopping()
                        data=response.read(min(1024**2,size-start+1))
                        if not data:break
                        if start+len(data)>size:raise CorruptPayload('Streaming response exceeds frozen size')
                        if start == 0:
                            check_prefix(part, data)
                        if shutil.disk_usage(self.c.RAW).free<self.policy.reserve_free_bytes+len(data):
                            raise OSError('Disk working-space reserve reached')
                        output.write(data);output.flush();start+=len(data)
                if start!=size:raise RetryableTransferError(f'Truncated streaming transfer: {start}/{size}')
                self.event(row['url'],'stream_transfer_complete',start)
                return start
        except urllib.error.HTTPError as exc:
            if exc.code in (400,401,403,404,410):raise SourceUnavailable(f'HTTP {exc.code}: streaming source unavailable') from exc
            raise RetryableTransferError(str(exc)) from exc
        except (urllib.error.URLError,TimeoutError,ConnectionError,http.client.HTTPException,ssl.SSLError) as exc:
            raise RetryableTransferError(str(exc)) from exc

    def fetch(self, row, part, size):
        if control_path(part).exists() or state_path(part).exists():
            raise SourceChanged('Segmented partial requires --download-engine aria2c; range resume refused')
        start=part.stat().st_size if part.exists() else 0
        if start>size:
            raise CorruptPayload('Partial exceeds manifest byte size')
        etag,modified=row.get('etag'),row.get('last_modified')
        chunk_size=self.chunk_bytes
        clean_chunks=0
        reset_deferral=True
        self.event(row['url'],'resume' if start else 'start',start)
        while start<size:
            self._stopping()
            for attempt in range(self.chunk_retries):
                request_size = max(chunk_size, 512) if start == 0 and part.name.endswith('.tar.gz.part') else chunk_size
                end=min(start+request_size,size)-1
                try:
                    data,new_etag,new_modified=self._fetch_chunk(row['url'],start,end,size,etag,modified,attempt)
                    break
                except RangeUnsupported as exc:
                    self.event(row['url'],'range_unsupported_try_stream',start,error=exc)
                    return self.fetch_stream(row,part,size)
                except SourceUnavailable as exc:
                    if 'HTTP 400' in str(exc) or 'HTTP 403' in str(exc):
                        self.event(row['url'],'bounded_request_rejected_try_stream',start,error=exc)
                        return self.fetch_stream(row,part,size)
                    raise
                except RetryableTransferError as exc:
                    self.event(row['url'],'chunk_retry',start,end-start+1,attempt+1,exc)
                    if attempt+1==self.chunk_retries:
                        raise
                    clean_chunks=0
                    chunk_size=max(self.minimum_chunk,chunk_size//2)
                    if self.c.STOP.wait(min(15,2**min(attempt,4))):
                        raise InterruptedError('Stop requested during network retry')
            self._stopping()
            if shutil.disk_usage(self.c.RAW).free<self.policy.reserve_free_bytes+len(data):
                raise OSError('Disk working-space reserve reached; partial retained')
            if start==0:
                check_prefix(part, data)
            with part.open('ab') as out:
                try:
                    out.write(data)
                    out.flush()
                except OSError:
                    # Roll back a local short write to the last complete chunk.
                    out.truncate(start)
                    raise
            start=end+1
            if etag is None and new_etag is not None or modified is None and new_modified is not None:
                etag=etag or new_etag;modified=modified or new_modified
                self.c.finish(row['url'],etag=etag,last_modified=modified)
            # Progress breaks a run of network deferrals; no lifetime retry limit.
            if reset_deferral:
                with self.c.connect() as db:
                    db.execute('DELETE FROM transfer_retry_state WHERE url=?',(row['url'],))
                reset_deferral=False
            clean_chunks+=1
            if clean_chunks>=16:
                chunk_size=min(self.chunk_bytes,chunk_size*2)
                clean_chunks=0
        return start

    def download_one(self, row):
        dest=Path(row['destination']);part=Path(str(dest)+'.part');size=row['expected_bytes']
        if not isinstance(size,int) or size<=0:
            raise ValueError('Resumable collection requires a manifest byte size')
        if not part.resolve().is_relative_to(self.c.RAW.resolve()):
            raise ValueError('Partial is outside this collection')
        with self.c.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            used=db.execute('SELECT coalesce(sum(reserved_bytes),0) FROM files').fetchone()[0]
            reserved=db.execute('SELECT reserved_bytes FROM files WHERE url=?',(row['url'],)).fetchone()[0]
            if used-reserved+size>self.policy.max_bytes:
                db.execute("UPDATE files SET status='budget_deferred',error='Incremental byte limit' WHERE url=?",(row['url'],))
                return
            db.execute('UPDATE files SET reserved_bytes=? WHERE url=?',(size,row['url']))
        dest.parent.mkdir(parents=True,exist_ok=True)
        try:
            self.fetch(row,part,size)
            self._stopping()
            try:
                digest=self.c.sha(part)
            except ValueError as exc:
                raise CorruptPayload(str(exc)) from exc
            self._stopping()
            part.replace(dest)
            self.c.finish(row['url'],status='downloaded',bytes=size,reserved_bytes=size,sha256=digest,completed_at=self.c.now(),error='')
            clear_segment_state(part)
            self.event(row['url'],'verified_complete',size)
            print('Downloaded',row['accession'],dest.name,round(size/1e6,1),'MB; verified',flush=True)
        except InterruptedError as exc:
            count=partial_bytes(row)
            self.c.finish(row['url'],status='queued',reserved_bytes=partial_reservation(row),error=str(exc))
        except RetryableTransferError as exc:
            self.defer(row,exc)
        except CorruptPayload as exc:
            count=partial_bytes(row)
            self.c.finish(row['url'],status='download_failed',reserved_bytes=partial_reservation(row),error='Integrity failure: '+str(exc))
            self.event(row['url'],'integrity_rejected',count,error=exc)
            self.c.STORAGE.clean_failed(url=row['url'])
            if not part.exists():clear_segment_state(part)
        except (SourceUnavailable,SourceChanged,OSError) as exc:
            count=partial_bytes(row)
            state='source_unavailable' if isinstance(exc,SourceUnavailable) else 'source_changed' if isinstance(exc,SourceChanged) else 'local_error'
            self.c.finish(row['url'],status=state,reserved_bytes=partial_reservation(row),error=str(exc)[:1500])
            self.event(row['url'],state,count,error=exc)
            print('Download requires review',dest.name,state,str(exc)[:150],flush=True)
