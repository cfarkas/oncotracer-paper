#!/usr/bin/env python3
"""Download a frozen normal-reference collection with byte limits, MD5 and 7-Zip verification."""
import argparse, concurrent.futures, fcntl, hashlib, importlib, json, os, shutil, signal, subprocess, sys, tempfile, threading, time
from pathlib import Path
from types import SimpleNamespace
from reference_expansion_common import *
sys.path.insert(0,str(FIG4/'scripts'))
import gather_blood_methylomes as core
import brain_geo_fallback as geo
import gzip
import tarfile
sys.path.insert(0,str(FIG4/'blood_menet/malignant_20261122/scripts'))
from resumable_transfer import ResumableTransfer, partial_bytes, partial_reservation
from aria2_transfer import Aria2Transfer, inspect_aria2

class PayloadVerifier:
 def __init__(self,manifest,destination,sevenzip,stop=None):
  self.by_path={str((destination/f['relative_path']).resolve()):f for f in manifest['files']}
  self.sevenzip=sevenzip;self.stop=stop or threading.Event()
  self.receipts=BASE/'integrity';self.receipts.mkdir(exist_ok=True)
 def __call__(self,path):
  path=Path(path);original=str(path.resolve()).removesuffix('.part');entry=self.by_path.get(original)
  h=hashlib.sha256();m=hashlib.md5();count=0
  with path.open('rb') as f:
   for chunk in iter(lambda:f.read(8*1024**2),b''):
    if self.stop.is_set():raise InterruptedError('Verification interrupted; partial retained')
    h.update(chunk);m.update(chunk);count+=len(chunk)
  if entry:
   if count!=entry['expected_bytes']:raise ValueError('Payload size differs from selected manifest')
   if entry['publisher_md5'] and m.hexdigest()!=entry['publisher_md5']:raise ValueError('Publisher MD5 mismatch; expected '+entry['publisher_md5']+' observed '+m.hexdigest()+'; payload not published')
   if entry.get('expected_sha256') and h.hexdigest()!=entry['expected_sha256']:raise ValueError('Frozen annotation SHA256 mismatch')
   if entry.get('kind') == 'GEO_ALLC':
    try:
     geo.check_allc(path)
    except (OSError, EOFError, UnicodeError, ValueError) as exc:
     raise ValueError('Invalid GEO methylation count file: '+str(exc)) from exc
   compressed=original.lower().endswith(('.gz','.bz2','.zip','.7z','.xz','.tar'))
   if compressed:
    with tempfile.TemporaryFile() as log:
     job=subprocess.Popen([self.sevenzip,'t','-bd','-bb0','-mmt=1',str(path)],stdout=log,stderr=subprocess.STDOUT)
     try:
      while job.poll() is None:
       if self.stop.wait(.2):raise InterruptedError('7-Zip verification interrupted')
      if job.returncode:
       log.seek(0);raise ValueError('7-Zip integrity failure: '+log.read()[-1500:].decode(errors='replace'))
     finally:
      if job.poll() is None:
       job.terminate()
       try:job.wait(timeout=5)
       except subprocess.TimeoutExpired:job.kill();job.wait()
   inner_gzips = 0
   if entry.get('accession') == 'GSE213950' and original.endswith('_adult_allc.tar.gz'):
    with path.open('rb') as content:
     outer_gzip = content.read(2) == b'\x1f\x8b'
    if not outer_gzip:
     try:
      with tarfile.open(path, 'r|') as archive:
       for member in archive:
        if member.isfile() and member.name.endswith('.tsv.gz'):
         with archive.extractfile(member) as payload, gzip.GzipFile(fileobj=payload) as reads:
          while reads.read(1024**2):
           if self.stop.is_set():raise InterruptedError('Archive verification interrupted')
         inner_gzips += 1
      if not inner_gzips:raise ValueError('Adult GEO TAR contains no ALLC gzip members')
     except (EOFError, gzip.BadGzipFile, tarfile.TarError) as exc:
      raise ValueError('Invalid ALLC archive member: '+str(exc)) from exc
   receipt=dict(url=entry['url'],verified_at=now(),source_bytes=count,sha256=h.hexdigest(),
      md5=m.hexdigest(),publisher_md5=entry['publisher_md5'],publisher_md5_verified=bool(entry['publisher_md5']),
      compressed_container_verified_with_7zip=compressed,verified_before_publish=True)
   if inner_gzips:receipt['inner_gzip_members_verified']=inner_gzips
   if entry.get('kind') == 'GEO_ALLC':
    receipt.update(original_archive=entry['annotations']['original_archive'], geo_series=entry['annotations']['geo_series'],
                   geo_sample=entry['annotations']['geo_sample'], same_cell=entry['sample'], allc_counts_checked=True)
   write_json(self.receipts/(hashlib.sha256(entry['url'].encode()).hexdigest()+'.json'),receipt)
  return h.hexdigest()

def validate_manifest(manifest,destination):
 if manifest['selected_new_payload_bytes']>manifest['additional_byte_ceiling']:raise ValueError('Manifest exceeds additional budget')
 urls=set();paths=set();total=0;bundles={}
 for f in manifest['files']:
  if safe_url(f['url'],raw=f['kind']=='ENA_FASTQ')!=f['url']:raise ValueError('Noncanonical URL')
  rel=Path(f['relative_path'])
  if rel.is_absolute() or '..' in rel.parts:raise ValueError('Unsafe destination path')
  if f['url'] in urls or rel in paths:raise ValueError('Duplicate URL/destination in manifest')
  if not (destination/rel).resolve().is_relative_to(destination.resolve()):raise ValueError('Destination escapes collection')
  if not isinstance(f['expected_bytes'],int) or f['expected_bytes']<=0:raise ValueError('Missing byte size')
  if f['kind']=='NEMO_ALLC' and not __import__('re').fullmatch('[0-9a-f]{32}',f.get('publisher_md5','')):raise ValueError('NeMO payload requires a valid publisher MD5')
  urls.add(f['url']);paths.add(rel);total+=f['expected_bytes'];bundles.setdefault(f['bundle'],[]).append(f)
 if total!=manifest['selected_new_payload_bytes']:raise ValueError('Manifest byte total mismatch')
 for name,files in bundles.items():
  if files[0]['kind']=='ENA_FASTQ' and files[0]['annotations']['ENA']['library_layout']=='PAIRED':
   if not any(f['url'].endswith('_1.fastq.gz') for f in files) or not any(f['url'].endswith('_2.fastq.gz') for f in files):raise ValueError('Incomplete paired-read selection: '+name)
 return total

def configure(destination):
 core.BASE=BASE;core.RAW=destination;core.DB=BASE/'collection.sqlite'

def fresh_reuse(row):
 """Recheck the read-only original catalog to avoid racing its continuing collector."""
 if not OLD_DB.exists():return False
 with readonly(OLD_DB) as db:
  old=db.execute('SELECT * FROM files WHERE url=?',(row['url'],)).fetchone()
  if not old or old['status'] not in COMPLETE:return False
  a=db.execute('SELECT * FROM archives WHERE url=?',(row['url'],)).fetchone()
  identity=existing_identity(dict(old),{row['url']:dict(a)} if a else {})
 if not identity:return False
 with core.connect() as db:
  db.execute('INSERT OR REPLACE INTO reuse_sources VALUES(?,?)',(row['url'],json.dumps(identity)))
 core.finish(row['url'],status='reused_original',bytes=identity['source_bytes'],sha256=identity['source_sha256'],reserved_bytes=0,completed_at=now(),error='')
 print('Reused original collection',row['accession'],Path(row['destination']).name,flush=True)
 return True

def collection_status():
 data=core.status()
 with core.connect() as db:
  paths=db.execute("SELECT destination,status,expected_bytes FROM files WHERE status IN ('downloading','queued','retry_wait','source_unavailable','source_changed','local_error') AND reserved_bytes>0").fetchall()
  retries=db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='transfer_events'").fetchone()
  if retries:
   data['network_transfer_events']={r[0]:r[1] for r in db.execute('SELECT event,count(*) FROM transfer_events GROUP BY event')}
   latest=db.execute('SELECT time,event,error FROM transfer_events ORDER BY id DESC LIMIT 1').fetchone()
   data['latest_transfer_event']=dict(latest) if latest else None
 partial=0;modified=None
 for row in paths:
  try:
   stat=Path(row['destination']+'.part').stat()
   partial+=partial_bytes(row);modified=max(modified or 0,stat.st_mtime)
  except FileNotFoundError:pass
 policy_path=BASE/'collection_policy.json'
 if policy_path.exists():
  saved_policy=json.loads(policy_path.read_text())
  data['download_engine']=saved_policy.get('download_engine','auto')
  data['connections_per_file']=saved_policy.get('connections_per_file',1)
 data['partial_progress_basis']='Contiguous prefix size for range; last aria2-reported received bytes for segmented files (may lag); never sparse apparent size'
 data['resumable_partial_bytes_unverified']=partial
 data['latest_partial_write_unix']=modified
 core.write_json(BASE/'collection_status.json',data)
 return data

def main():
 global BASE
 ap=argparse.ArgumentParser(description=__doc__)
 ap.add_argument('--collection',choices=sorted(COLLECTIONS),required=True)
 ap.add_argument('--destination',type=Path)
 ap.add_argument('--workers',type=int,default=2)
 ap.add_argument('--download-engine',choices=['range','aria2c','auto'],default=None,help='Resume saved engine (initial default: range). aria2c uses multiple connections for publisher-checksummed FASTQ files')
 ap.add_argument('--connections-per-file',type=int,default=None)
 ap.add_argument('--aria2-executable',default='aria2c')
 ap.add_argument('--chunk-mib',type=int,default=4)
 ap.add_argument('--chunk-retries',type=int,default=12)
 ap.add_argument('--network-timeout',type=int,default=120)
 ap.add_argument('--archive-threads',type=int,default=4)
 ap.add_argument('--reserve-free-bytes',type=int,default=500_000_000_000)
 ap.add_argument('--retry-failed',action='store_true')
 ap.add_argument('--status',action='store_true')
 ap.add_argument('--verify-existing',choices=['size','sha256'],default='size')
 ap.add_argument('--plan',action='store_true')
 args=ap.parse_args()
 BASE=EXPANSION/args.collection
 manifest_path=BASE/'download_manifest.json'
 if not manifest_path.exists():ap.error('Run preparation first')
 manifest=json.loads(manifest_path.read_text());destination=args.destination or Path(manifest['destination'])
 if not destination.is_absolute():ap.error('--destination must be absolute')
 if min(args.workers,args.archive_threads,args.chunk_mib,args.chunk_retries,args.network_timeout)<1:ap.error('Positive worker, thread, chunk and retry settings required')
 configure(destination)
 if core.DB.exists():
  with readonly(core.DB) as c:
   saved=c.execute("SELECT value FROM settings WHERE name='raw_directory'").fetchone()
   if saved:
    if args.destination and destination.resolve()!=Path(saved[0]).resolve():ap.error('Existing catalog already uses another destination; move data explicitly before changing it')
    destination=Path(saved[0]);configure(destination)
 total=validate_manifest(manifest,destination)
 if args.plan:
  print(json.dumps(dict(destination=str(destination),new_payload_bytes=total,byte_ceiling=manifest['additional_byte_ceiling'],files=len(manifest['files']),studies=manifest['selected_new_studies'],raw_runs=manifest['raw_runs'],reuse_files=manifest['reused_files']),indent=2));return
 if args.status:
  if core.DB.exists():print(json.dumps(collection_status(),indent=2))
  else:print(json.dumps(dict(stage='prepared_not_launched',new_payload_bytes=total),indent=2))
  return
 saved_policy=json.loads((BASE/'collection_policy.json').read_text()) if (BASE/'collection_policy.json').exists() else {}
 if args.connections_per_file is None:args.connections_per_file=saved_policy.get('connections_per_file',1)
 if not 1<=args.connections_per_file<=16:ap.error('--connections-per-file must be 1..16')
 engine=args.download_engine or saved_policy.get('download_engine','auto');aria_info=inspect_aria2(args.aria2_executable) if engine!='range' else {}
 if engine=='auto':engine='aria2c' if aria_info.get('available') else 'range'
 if engine=='aria2c' and not aria_info.get('available'):ap.error('aria2c cannot run: '+str(aria_info))
 print('Download engine',engine,'connections per file',args.connections_per_file if engine=='aria2c' else 1,flush=True)
 lock=(BASE/'.collector.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 lock.seek(0);lock.truncate();lock.write(str(os.getpid()));lock.flush()
 sevenzip=shutil.which('7zz') or shutil.which('7z') or shutil.which('7za')
 if not sevenzip:ap.error('7-Zip is required (7z or 7zz)')
 def stop(signum,frame):core.STOP.set();print('Stop requested; keeping active partials for resume',flush=True)
 signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
 policy=SimpleNamespace(max_bytes=manifest['additional_byte_ceiling'],raw_dir=destination,workers=args.workers,
  reserve_free_bytes=args.reserve_free_bytes,unknown_file_reservation=32_000_000_000,series_file=None,
  clean_failed=True,archive_7z=True,archive_threads=args.archive_threads,archive_level=3,
  archive_min_bytes=10*1024**2,archive_min_saving=.05,archive_limit=None,restore_archive=None)
 digest=sha(manifest_path)
 if core.DB.exists():
  with readonly(core.DB) as c:
   saved=c.execute("SELECT value FROM settings WHERE name='increment_manifest_sha256'").fetchone()
   if saved and saved[0]!=digest:raise ValueError('Manifest changed after launch; preserve the original manifest')
 core.initialize(policy)
 with core.connect() as c:
  c.executescript('CREATE TABLE IF NOT EXISTS reuse_sources(url TEXT PRIMARY KEY,identity_json TEXT);')
  for f in manifest['files']:
   c.execute('INSERT OR IGNORE INTO series VALUES(?,?,?,?,?,?,?)',(f['accession'],'Normal reference expansion',0,f['priority'],'screened','',''))
   c.execute('INSERT OR IGNORE INTO files VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
    (f['url'],f['accession'],f['sample'],f['title'],json.dumps(f['annotations']),f['assay'],f['priority'],str(destination/f['relative_path']),f['expected_bytes'],0,'queued',None,None,None,None,'',None))
  c.execute("INSERT OR REPLACE INTO settings VALUES('discovery_complete','true')")
  c.execute("INSERT OR REPLACE INTO settings VALUES('increment_manifest_sha256',?)",(digest,))
 if args.collection == 'brain':
  with core.connect() as db:
   alternatives = geo.activate(BASE, db, manifest, destination)
  if alternatives:
   policy.balance_geo_allc = True
   manifest = dict(manifest, files=manifest['files']+alternatives)
 write_json(BASE/'collection_policy.json',dict(created_at=now(),additional_byte_ceiling=policy.max_bytes,manifest_sha256=digest,
  destination=str(destination),new_payload_bytes_planned=total,original_collection=str(OLD_DB),original_collection_read_only=True,
  scope=manifest['scope'],
  raw_fastq_download=False,whole_paired_runs=True,reuse_counts_towards_increment=False,
  budget_basis='Original downloaded file sizes before optional 7-Zip compaction',
  validation='Source byte size, ENA publisher MD5 when supplied, SHA256, 7-Zip container test before publishing completed files',
  seven_zip='Existing gzip retained and tested; new uncompressed files compacted only with 5% saving and exact SHA256 roundtrip',
  cleanup='Delete corrupt/integrity-rejected partials only; retain complete chunks through network failures, source unavailability and local I/O errors; original collection preserved',
  download_engine=engine,aria2=aria_info,connections_per_file=args.connections_per_file if engine=='aria2c' else 1,
  aria2_scope='Publisher-MD5 NeMO payloads; remaining sources use bounded ranges',
  network_retry=dict(chunk_bytes=args.chunk_mib*1024**2,chunk_retries=args.chunk_retries,timeout=args.network_timeout,automatic_backoff=True,prefer_resuming_partials=True),
  training='Download eligibility is separate from training admission; hold out donors and publication families; no Figure 4 results changed'))
 core.sha=PayloadVerifier(manifest,destination,sevenzip,core.STOP)
 expected={f['url']:f['expected_bytes'] for f in manifest['files']}
 core.remote_info=lambda url:(expected[url],None,None)
 core.STORAGE=core.Storage(core,policy)
 core.reconcile_completed(args.verify_existing)
 core.STORAGE.clean_failed(metadata=True)
 if args.retry_failed:
  from collection_recovery import retry_failed_files
  retry_failed_files(core,manifest)
 transport_options=dict(chunk_bytes=args.chunk_mib*1024**2,chunk_retries=args.chunk_retries,timeout=args.network_timeout)
 transfer=(Aria2Transfer(core,policy,manifest,executable=aria_info['executable'],connections=args.connections_per_file,**transport_options) if engine=='aria2c' else ResumableTransfer(core,policy,**transport_options))
 # Restore conservative segmented reservations after the legacy initializer.
 with core.connect() as c:
  for r in c.execute("SELECT * FROM files WHERE status IN ('queued','retry_wait') AND reserved_bytes>0").fetchall():
   c.execute('UPDATE files SET reserved_bytes=? WHERE url=?',(partial_reservation(r),r['url']))
 def worker():
  while not core.STOP.is_set():
   row=transfer.claim()
   if row is None:
    if transfer.waiting():core.STOP.wait(2);continue
    return
   try:
    if fresh_reuse(row):continue
    transfer.download_one(row)
   except Exception as exc:
    part=Path(row['destination']+'.part')
    core.finish(row['url'],status='local_error',reserved_bytes=partial_reservation(row),error=str(exc)[:1500])
    transfer.event(row['url'],'unexpected_error_partial_retained',partial_bytes(row),error=exc)
    print('Download requires review',part.name,str(exc)[:200],flush=True)
 done=threading.Event()
 with concurrent.futures.ThreadPoolExecutor(max_workers=1) as archive_pool:
  archival=archive_pool.submit(core.STORAGE.worker,done)
  try:
   with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
    futures=[pool.submit(worker) for _ in range(args.workers)]
    while not all(f.done() for f in futures):
     collection_status()
     if archival.done() and archival.exception():core.STOP.set();raise archival.exception()
     time.sleep(5)
    for f in futures:f.result()
  finally:done.set()
  while not archival.done():collection_status();time.sleep(5)
  archival.result()
 core.STORAGE.clean_failed(metadata=True);core.export();status=collection_status()
 print(json.dumps(status,indent=2),flush=True)
 if any(status['files_by_status'].get(k,0) for k in ['download_failed','source_unavailable','source_changed','local_error','budget_deferred','disk_deferred']):raise SystemExit(2)

if __name__=='__main__':main()
