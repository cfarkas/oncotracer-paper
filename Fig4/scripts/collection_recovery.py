"""Requeue public reference files only after checking their frozen identity."""
import concurrent.futures
import hashlib
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

TERMINAL = ('download_failed', 'source_unavailable', 'source_changed', 'local_error')

def utcnow():
    return datetime.now(timezone.utc).isoformat()

def probe_public_file(url, expected_bytes=None, timeout=25):
    """A small canonical GET; a HEAD denial does not establish file availability."""
    request = urllib.request.Request(url, headers={
        'User-Agent': 'MethylomeResearchCollection/1.0',
        'Range': 'bytes=0-1023', 'Accept-Encoding': 'identity'})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status = response.status
            content_range = response.headers.get('Content-Range', '')
            match = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', content_range)
            if status == 206:
                if not match or int(match[1]) != 0:
                    return dict(available=False, reason='Unexpected probe range', content_range=content_range)
                size = int(match[3])
                read_size = min(1024, int(match[2])+1)
            elif status == 200:
                size = int(response.headers.get('Content-Length') or 0)
                read_size = min(1024, size) if size else 1024
            else:
                return dict(available=False, reason='Unexpected HTTP status', http_status=status)
            prefix = response.read(read_size)
            if expected_bytes and size != expected_bytes:
                return dict(available=False, reason='Remote size differs from frozen manifest', remote_bytes=size)
            if not size or len(prefix) != read_size or prefix.lstrip().lower().startswith((b'<html', b'<!doctype')):
                return dict(available=False, reason='Missing size, truncated probe or HTML response')
            return dict(available=True, http_status=status, remote_bytes=size,
                        prefix_sha256=hashlib.sha256(prefix).hexdigest(),
                        etag=response.headers.get('ETag'), last_modified=response.headers.get('Last-Modified'))
    except Exception as exc:
        return dict(available=False, reason=str(exc), http_status=getattr(exc, 'code', None))

def current_ena_run(run, timeout=30):
    if not re.fullmatch(r'[SED]RR\d{5,}', run):
        raise ValueError('Invalid ENA run accession: '+run)
    url = 'https://www.ebi.ac.uk/ena/portal/api/filereport?'+urllib.parse.urlencode(dict(
        accession=run, result='read_run', fields='run_accession,fastq_ftp,fastq_md5,fastq_bytes', format='json'))
    with urllib.request.urlopen(url, timeout=timeout) as response:
        records = json.load(response)
    identities = {}
    for record in records:
        if record.get('run_accession') != run:
            continue
        urls, hashes, sizes = (record.get(k, '').split(';') for k in ('fastq_ftp','fastq_md5','fastq_bytes'))
        if len({len(urls),len(hashes),len(sizes)}) != 1:
            raise ValueError('Unpaired ENA identities')
        for uri, digest, size in zip(urls, hashes, sizes):
            if uri and re.fullmatch(r'[0-9a-f]{32}', digest):
                identities['https://'+uri.removeprefix('ftp://').removeprefix('https://')] = dict(md5=digest, bytes=int(size))
    return dict(checked_at=utcnow(), source_url=url, files=identities)

def retry_failed_files(core, manifest, workers=2):
    """Called by the collector while it owns its lock; never alter successful rows."""
    entries = {f['url']: f for f in manifest['files']}
    with core.connect() as db:
        db.executescript('CREATE TABLE IF NOT EXISTS source_retry_schedule(url TEXT PRIMARY KEY,attempts INTEGER,next_retry REAL,last_decision TEXT); CREATE TABLE IF NOT EXISTS transfer_overrides(url TEXT PRIMARY KEY,engine TEXT,reason TEXT,updated_at TEXT);')
        rows = [dict(r) for r in db.execute(
            """SELECT f.* FROM files f LEFT JOIN source_retry_schedule s ON s.url=f.url
               WHERE f.status IN (?,?,?,?) AND (s.next_retry IS NULL OR s.next_retry<=?)
               ORDER BY CASE WHEN f.status='source_unavailable' THEN 1 ELSE 0 END,
                        COALESCE(s.next_retry,0),f.priority,f.url LIMIT 64""", (*TERMINAL,time.time()))]

    rows = [r for r in rows if r['url'] in entries]
    if not rows:return dict(reviewed_files=0,requeued_files=0,records=[])
    audit = Path(core.BASE)/'recovery'; audit.mkdir(exist_ok=True)
    runs = sorted({entries[r['url']]['bundle'] for r in rows
                   if entries[r['url']].get('kind') == 'ENA_FASTQ'})
    identities = {}
    def ena(run):
        try: return run, current_ena_run(run)
        except Exception as exc: return run, dict(error=str(exc))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        identities.update(pool.map(ena, runs))
    def check(row):
        if getattr(core,'STOP',None) is not None and core.STOP.is_set():
            return dict(url=row['url'],accession=row['accession'],decision='cancelled_by_stop')
        entry = entries[row['url']]
        record = dict(url=row['url'], accession=row['accession'], previous_status=row['status'],
                      previous_error=row['error'], expected_bytes=entry['expected_bytes'], checked_at=utcnow())
        if entry.get('kind') == 'ENA_FASTQ':
            identity = identities.get(entry['bundle'], {}).get('files', {}).get(row['url'])
            record['publisher_identity'] = identity
            metadata_error = identities.get(entry['bundle'], {}).get('error')
            legacy_tls = row['status'] == 'local_error' and re.fullmatch(
                r'\[SYS\] unknown error \(_ssl\.c:\d+\)', row['error'] or '')
            can_retry = row['status'] == 'download_failed' or legacy_tls
            if (metadata_error and can_retry and re.fullmatch(r'[0-9a-f]{32}', entry['publisher_md5'])
                    and urllib.parse.urlsplit(row['url']).netloc == 'ftp.sra.ebi.ac.uk'
                    and row['url'].startswith('https://ftp.sra.ebi.ac.uk/vol1/fastq/')):
                return record | dict(decision='requeued', metadata_error=metadata_error,
                                     reason='ENA metadata request failed; retry the frozen ENA file with mandatory full size and publisher MD5 verification')
            if not identity or identity['md5'] != entry['publisher_md5'] or identity['bytes'] != entry['expected_bytes']:
                return record | dict(decision='held_for_source_review', reason='ENA did not reconfirm the frozen size and MD5')
            if can_retry:
                return record | dict(decision='requeued', reason='ENA reconfirmed size and MD5; retry the transfer with full payload verification')
        elif entry.get('kind') == 'NEMO_ALLC':
            # Identity remains pinned to the validated publisher BDBag. Final download must match it.
            record['publisher_md5'] = entry['publisher_md5']
        record['probe'] = probe_public_file(row['url'], entry['expected_bytes'])
        if not record['probe']['available']:
            return record | dict(decision='still_unavailable', reason=record['probe']['reason'])
        if row['status'] == 'local_error':
            # Disk/permission failures are not repaired by a remote probe.
            return record | dict(decision='held_for_local_review', reason=row['error'])
        if row['status'] == 'source_changed':
            return record | dict(decision='held_for_source_review', reason='Existing partial/source identity needs explicit reconciliation')
        return record | dict(decision='requeued')
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for record in pool.map(check, rows):
            if record['decision']=='cancelled_by_stop':continue
            if record['decision'] == 'requeued':
                with core.connect() as db:
                    changed = db.execute("UPDATE files SET status='queued',error='',priority=min(priority,-100) WHERE url=? AND status=? AND COALESCE(error,'')=?",
                                         (record['url'], record['previous_status'], record['previous_error'] or '')).rowcount
                    if not changed:
                        continue
                    if db.execute("SELECT 1 FROM sqlite_master WHERE name='transfer_retry_state'").fetchone():
                        db.execute('DELETE FROM transfer_retry_state WHERE url=?', (record['url'],))
                    if 'aria2 exit' in record['previous_error'] and record['previous_status']=='source_unavailable':
                        db.execute('INSERT OR REPLACE INTO transfer_overrides VALUES(?,?,?,?)',
                            (record['url'],'range','Canonical public GET succeeded after aria2 failed; preserve any useful segmented partial',utcnow()))
            with core.connect() as db:
                previous=db.execute('SELECT attempts FROM source_retry_schedule WHERE url=?',(record['url'],)).fetchone()
                attempts=(previous[0] if previous else 0)+1
                delay=min(21600,900*2**min(attempts-1,5))
                db.execute('INSERT OR REPLACE INTO source_retry_schedule VALUES(?,?,?,?)',
                    (record['url'],attempts,time.time()+delay,record['decision']))
                record['next_source_recheck_seconds']=delay
            results.append(record)
            print('Recovery', record['accession'], Path(urllib.parse.urlparse(record['url']).path).name,
                  record['decision'], flush=True)
    report = dict(completed_at=utcnow(), reviewed_files=len(results), requeued_files=sum(
        r['decision']=='requeued' for r in results), records=results, ENA_checks=identities,
        policy='Canonical public GET and frozen identity; successful files and expected checksums unchanged')
    name = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'.json'
    core.write_json(audit/name, report); core.write_json(audit/'latest.json', report)
    return report
