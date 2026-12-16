#!/usr/bin/env python3
"""One command for methylome download status, recovery and continuous resumption."""
import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import os
import signal
import sqlite3
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from collection_recovery import retry_failed_files, TERMINAL
import brain_geo_fallback as geo

FIG4=Path(__file__).resolve().parents[1]
CONTROL=FIG4/'download_control'
EXPANSION=FIG4/'reference_expansion_20261123'
MALIGNANT=FIG4/'blood_menet/malignant_20261122'
ERYTHROID=FIG4/'blood_menet/reference_correction_20261124'
COLLECTIONS={
 'blood': dict(base=FIG4/'blood_menet',script=FIG4/'scripts/gather_blood_methylomes.py',workers=2,folder='blood_methylomes_1TB'),
 'malignant': dict(base=MALIGNANT,script=MALIGNANT/'scripts/02_download_malignant_collection.py',workers=6,folder='malignant_methylomes_additional_1TB'),
 'normal_blood': dict(base=EXPANSION/'normal_blood',script=FIG4/'scripts/download_reference_expansion.py',workers=1,folder='normal_blood_reference_expansion'),
 'brain': dict(base=EXPANSION/'brain',script=FIG4/'scripts/download_reference_expansion.py',workers=2,folder='brain_methylomes_2TB'),
 'additional': dict(base=EXPANSION/'additional',script=FIG4/'scripts/download_reference_expansion.py',workers=1,folder='independent_references_20261124'),
 'erythroid': dict(base=ERYTHROID,script=FIG4/'blood_menet/scripts/36_gather_erythroid_references.py',workers=2,folder='erythroid_references'),
}
STOP=threading.Event()

def now():return datetime.now(timezone.utc).isoformat()
def load(path,default=None):
 try:return json.loads(Path(path).read_text())
 except FileNotFoundError:return default

def write(path,value):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 tmp=path.with_name(path.name+'.'+str(os.getpid())+'.tmp')
 tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)

def connect(path,readonly=False):
 conn=sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True,timeout=30) if readonly else sqlite3.connect(path,timeout=30)
 conn.row_factory=sqlite3.Row;return conn

def command_matches(name,argv):
 spec=COLLECTIONS[name]
 if str(spec['script']) not in argv:return False
 if name in ('normal_blood','brain','additional'):
  return '--collection' in argv and argv[argv.index('--collection')+1:argv.index('--collection')+2]==[name]
 return True

def process_arguments(pid):
 try:return Path(f'/proc/{pid}/cmdline').read_bytes().decode().strip('\0').split('\0')
 except (FileNotFoundError,PermissionError,ProcessLookupError):return []

def worker_pid(name):
 spec=COLLECTIONS[name];candidates=[]
 launch=load(spec['base']/'launch.json',{})
 if launch.get('pid'):candidates.append(int(launch['pid']))
 try:
  token=(spec['base']/'.collector.lock').read_text().strip()
  if token.isdigit():candidates.append(int(token))
 except FileNotFoundError:pass
 for pid in candidates:
  if command_matches(name,process_arguments(pid)):return pid
 # Legacy launches may not have written their PID in the lock file.
 for p in Path('/proc').iterdir():
  if p.name.isdigit() and int(p.name)!=os.getpid() and command_matches(name,process_arguments(p.name)):
   return int(p.name)
 return None

def code_identity(name):
 spec=COLLECTIONS[name]
 paths=[spec['script'],FIG4/'scripts/gather_blood_methylomes.py',FIG4/'scripts/collection_recovery.py',FIG4/'scripts/brain_geo_fallback.py',
        MALIGNANT/'scripts/resumable_transfer.py',MALIGNANT/'scripts/aria2_transfer.py']
 digest=hashlib.sha256()
 for path in paths:digest.update(str(path.relative_to(FIG4)).encode()+b'\0'+path.read_bytes())
 return digest.hexdigest()

def relevant_rows(name):
 spec=COLLECTIONS[name];dbpath=spec['base']/'collection.sqlite'
 if not dbpath.exists():return []
 with connect(dbpath,True) as db:
  rows=[dict(r) for r in db.execute('SELECT status,accession,count(*) AS n,coalesce(sum(bytes),0) AS bytes FROM files GROUP BY status,accession')]
  allowed=db.execute("SELECT value FROM settings WHERE name='allowed_series'").fetchone() if name=='blood' else None
 if allowed:
  accs=set(json.loads(allowed[0]));rows=[r for r in rows if r['accession'] in accs]
 return rows

def status(name):
 spec=COLLECTIONS[name];pid=worker_pid(name)
 if name=='erythroid':
  m=load(ERYTHROID/'raw_data/erythroid_download_manifest.json',{})
  return dict(collection=name,pid=pid,status='running' if pid else 'complete' if m.get('failed_files')==0 and m.get('completed_files') else 'not_complete',
              verified_files=m.get('completed_files',0),verified_bytes=m.get('completed_bytes',0),failed_files=m.get('failed_files',0),destination=m.get('destination'))
 rows=relevant_rows(name);counts={};sizes={}
 for r in rows:counts[r['status']]=counts.get(r['status'],0)+r['n'];sizes[r['status']]=sizes.get(r['status'],0)+r['bytes']
 complete={'downloaded','archived','reused_existing','reused_original'}
 manifest=load(spec['base']/'download_manifest.json',{})
 saved=load(spec['base']/'collection_status.json',{})
 report=dict(collection=name,pid=pid,status='running' if pid else 'not_prepared' if not rows else 'waiting_for_retry' if any(counts.get(k,0) for k in TERMINAL) else 'waiting_for_worker' if any(counts.get(k,0) for k in ('queued','retry_wait','downloading','existing_pending')) else 'complete',
             files_by_status=counts,verified_files=sum(counts.get(k,0) for k in complete),verified_bytes=sum(sizes.get(k,0) for k in complete),
             planned_bytes=manifest.get('selected_new_payload_bytes'),destination=manifest.get('destination') or saved.get('physical_raw_directory'),
             unverified_partial_bytes=saved.get('resumable_partial_bytes_unverified',0))
 dbpath=spec['base']/'collection.sqlite'
 if dbpath.is_file():
  with connect(dbpath,True) as db:
   tables={r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
   due=[]
   if 'source_retry_schedule' in tables:
    value=db.execute("SELECT min(s.next_retry) FROM source_retry_schedule s JOIN files f USING(url) WHERE f.status IN (?,?,?,?)", TERMINAL).fetchone()[0]
    if value is not None:due.append(value)
   if 'transfer_retry_state' in tables:
    value=db.execute("SELECT min(s.retry_at) FROM transfer_retry_state s JOIN files f USING(url) WHERE f.status='retry_wait'").fetchone()[0]
    if value is not None:due.append(value)
   if due:
    report['next_retry_local']=datetime.fromtimestamp(max(time.time(),min(due)),timezone.utc).astimezone().isoformat(timespec='seconds')
   if 'geo_allc_sources' in tables:
    total,verified,saving=db.execute("""SELECT count(*),coalesce(sum(a.status IN ('archived','downloaded','reused_original')),0),
       coalesce(sum(o.expected_bytes-a.expected_bytes),0) FROM geo_allc_sources g JOIN files a ON a.url=g.geo_url JOIN files o ON o.url=g.original_url""").fetchone()
    report.update(same_cell_geo_selected=total,same_cell_geo_verified=verified,active_planned_bytes=(report['planned_bytes'] or 0)-saving)
 return report

def show(names):
 report=dict(checked_at=now(),collections=[status(name) for name in names],supervisor=load(CONTROL/'supervisor.json',{}))
 if report['supervisor'].get('pid'):
  report['supervisor']['process_exists']=str(Path(__file__).resolve()) in process_arguments(report['supervisor']['pid'])
 print(json.dumps(report,indent=2),flush=True);return report

def stop_worker(name,timeout=50):
 pid=worker_pid(name)
 if not pid:return True
 if not command_matches(name,process_arguments(pid)):raise RuntimeError('PID identity changed; refusing to signal it')
 print(now(),'Stopping',name,'PID',pid,'with resumable partials retained',flush=True)
 os.kill(pid,signal.SIGTERM);deadline=time.monotonic()+timeout
 while time.monotonic()<deadline:
  if not command_matches(name,process_arguments(pid)):return True
  time.sleep(.5)
 print(name,'is still finishing a safe stop; no forced kill',flush=True);return False

def pending(name):
 rows=relevant_rows(name)
 if any(r['status'] in ('queued','retry_wait','downloading','existing_pending') and r['n'] for r in rows):
  return True
 if name=='brain' and any(r['status']=='source_unavailable' for r in rows):
  base=COLLECTIONS[name]['base']
  with connect(base/'collection.sqlite',True) as db:
   return bool(geo.choices(base,db))
 return False

def worker_command(name):
 spec=COLLECTIONS[name]
 if name=='erythroid':return ['bash',str(FIG4/'01_gather_erythroid_methylomes.sh'),'--workers','2']
 cmd=[sys.executable,'-u',str(spec['script'])]
 if name in ('normal_blood','brain','additional'):cmd+=['--collection',name]
 cmd+=['--workers',str(spec['workers']),'--archive-threads','2']
 if name=='blood':cmd+=['--archive-7z','--clean-failed','--verify-existing','size']
 else:cmd+=['--download-engine','aria2c','--connections-per-file','1','--chunk-mib','32','--network-timeout','120']
 return cmd

def launch_worker(name):
 if worker_pid(name):return None
 spec=COLLECTIONS[name];spec['base'].mkdir(parents=True,exist_ok=True)
 logs=spec['base']/'logs';logs.mkdir(exist_ok=True)
 cmd=worker_command(name);log=logs/'unified_download.log'
 with log.open('ab',buffering=0) as stream:
  stream.write(('\n'+now()+' '+json.dumps(cmd)+'\n').encode())
  child=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True,cwd=FIG4.parent)
 write(spec['base']/'launch.json',dict(pid=child.pid,started_at=now(),command=cmd,log=str(log),code_identity=code_identity(name),managed_by=str(Path(__file__).resolve()),GPU=False))
 print(now(),'Started',name,'PID',child.pid,flush=True);return child

def recovery_adapter(base):
 return SimpleNamespace(BASE=base,connect=lambda:connect(base/'collection.sqlite'),write_json=write,now=now,STOP=STOP)

def review_original_scope():
 base=COLLECTIONS['blood']['base'];p=base/'collection.sqlite'
 if not p.exists():return
 with connect(p) as db:
  rows=[dict(r) for r in db.execute("SELECT url,accession,status,error FROM files WHERE accession='GSE158224' AND status='download_failed'")]
  if rows:
   write(CONTROL/'excluded_liver_mitochondrial_controls.json',dict(reviewed_at=now(),evidence='GEO GSE158224: HepaRG liver progenitor cell line, mitochondrial DNA enrichment; not a blood or brain cell reference',previous_records=rows))
   db.execute("UPDATE files SET status='excluded_scope',error='GSE158224 HepaRG mitochondrial controls: outside blood/brain reference scope; prior errors preserved in download_control audit' WHERE accession='GSE158224' AND status='download_failed'")

def recover(name):
 if name in ('blood','erythroid'):return
 spec=COLLECTIONS[name];manifest=load(spec['base']/'download_manifest.json')
 if manifest and (spec['base']/'collection.sqlite').exists():
  if name=='brain':
   with connect(spec['base']/'collection.sqlite',True) as db:
    extras=geo.active_entries(db)
    blocked=db.execute("SELECT 1 FROM files WHERE accession=? AND status='source_unavailable' AND error LIKE '%403%' LIMIT 1",(geo.PARENT,)).fetchone()
   if extras:manifest=dict(manifest,files=manifest['files']+extras)
  report=retry_failed_files(recovery_adapter(spec['base']),manifest)
  if report['reviewed_files']:print(name,'reviewed',report['reviewed_files'],'requeued',report['requeued_files'],flush=True)
  if name=='brain' and blocked and not STOP.is_set():geo.build_index(spec['base'],manifest,STOP)

def reset_retries(db):
 tables={r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
 if 'source_retry_schedule' in tables:
  db.execute("UPDATE source_retry_schedule SET next_retry=0 WHERE url IN (SELECT url FROM files WHERE status IN (?,?,?,?))",TERMINAL)
 if 'transfer_retry_state' in tables:
  db.execute("UPDATE transfer_retry_state SET retry_at=0 WHERE url IN (SELECT url FROM files WHERE status='retry_wait')")

def supervise(args,names):
 CONTROL.mkdir(exist_ok=True)
 lock=(CONTROL/'.supervisor.lock').open('a')
 try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 except BlockingIOError:
  print('The download supervisor is already running. Use status to inspect it.');return
 lock.seek(0);lock.truncate();lock.write(str(os.getpid()));lock.flush()
 signal.signal(signal.SIGTERM,lambda *_:STOP.set());signal.signal(signal.SIGINT,lambda *_:STOP.set())
 children={};last_launch={};launch_failures={};recovery_jobs={}
 recovery_pool=concurrent.futures.ThreadPoolExecutor(max_workers=2)
 write(CONTROL/'supervisor.json',dict(pid=os.getpid(),started_at=now(),collections=names,mode='continuous_retry',interval_seconds=args.interval))
 review_original_scope()
 if args.action=='retry-failed':write(CONTROL/'retry_requested.json',dict(at=now(),collections=names))
 try:
  while not STOP.is_set():
   retry_request=CONTROL/'retry_requested.json'
   if retry_request.exists():
    requested=load(retry_request,{})
    for name in requested.get('collections',[]):
     if name not in COLLECTIONS:continue
     dbpath=COLLECTIONS[name]['base']/'collection.sqlite'
     if dbpath.exists():
      with connect(dbpath) as db:
       reset_retries(db)
    retry_request.unlink(missing_ok=True)
   for name in names:
    if STOP.is_set():break
    spec=COLLECTIONS[name]
    if name not in ('blood','erythroid') and not (spec['base']/'download_manifest.json').exists():continue
    try:
     pid=worker_pid(name);saved=load(spec['base']/'launch.json',{})
     if pid and args.refresh_workers and saved.get('code_identity')!=code_identity(name):
      if not stop_worker(name):continue
      pid=None
     # Slow or unavailable hosts must not block supervision of other collections.
     if name not in recovery_jobs or recovery_jobs[name].done():
      if name in recovery_jobs:
       try:recovery_jobs[name].result()
       except Exception as exc:print(now(),name,'source review will retry:',repr(exc),flush=True)
      recovery_jobs[name]=recovery_pool.submit(recover,name)
     if name in children and children[name].poll() is not None:
      returncode=children[name].wait();children.pop(name)
      launch_failures[name]=(launch_failures.get(name,0)+1) if returncode else 0
     start_needed=not worker_pid(name) and (pending(name) if name!='erythroid' else status(name)['status']=='not_complete')
     if name not in ('blood','erythroid') and not (spec['base']/'collection.sqlite').exists():start_needed=True
     delay=min(1800,30*2**min(launch_failures.get(name,0),6))
     if start_needed and time.monotonic()-last_launch.get(name,-1e20)>=delay:
      child=launch_worker(name)
      if child:children[name]=child;last_launch[name]=time.monotonic()
    except Exception as exc:
     print(now(),name,'supervisor will retry:',repr(exc),flush=True)
     write(CONTROL/(name+'_manager_error.json'),dict(at=now(),error=repr(exc)))
   snapshot=dict(checked_at=now(),collections=[status(name) for name in names],supervisor_pid=os.getpid())
   write(CONTROL/'status.json',snapshot)
   if args.once:break
   STOP.wait(args.interval)
 finally:
  if STOP.is_set():
   for name in names:stop_worker(name)
  recovery_pool.shutdown(wait=True,cancel_futures=True)
  write(CONTROL/'supervisor_exit.json',dict(pid=os.getpid(),finished_at=now(),stop_requested=STOP.is_set(),once=args.once))


def selected(values):
 if not values or 'all' in values:return list(COLLECTIONS)
 return list(dict.fromkeys(values))

def main():
 argv=sys.argv[1:]
 if argv and (argv[0]=='bootstrap' or any(v in argv for v in ['--offline','--bootstrap-only'])):
  rest=argv[1:] if argv[0]=='bootstrap' else argv
  raise SystemExit(subprocess.call([sys.executable,str(FIG4/'scripts/gather_all_methylome_data.py'),*rest]))
 if argv==['--plan']:argv=['plan']
 ap=argparse.ArgumentParser(description=__doc__)
 ap.add_argument('action',nargs='?',default='resume',choices=['status','plan','run','resume','retry-failed','retry-now','stop','discover','prepare'])
 ap.add_argument('--collection',action='append',choices=['all',*COLLECTIONS])
 ap.add_argument('--destination',type=Path,help='Base destination for fresh preparation; existing locations are preserved')
 ap.add_argument('--foreground',action='store_true',help='Keep the continuous supervisor in this terminal')
 ap.add_argument('--once',action='store_true',help='One supervision cycle; collectors remain running')
 ap.add_argument('--interval',type=int,default=30,help='Supervisor check interval; per-file source retries back off from 15 minutes to 6 hours')
 ap.add_argument('--refresh-workers',action='store_true',help='Safely restart workers using superseded download code')
 args=ap.parse_args(argv);names=selected(args.collection)
 if args.action=='retry-now':args.action='retry-failed'
 if args.interval<5:ap.error('--interval must be at least 5 seconds')
 if args.destination and not args.destination.is_absolute():ap.error('--destination must be absolute')
 if args.destination and args.action!='prepare':ap.error('--destination is used during fresh preparation, not to silently relocate active downloads')
 if args.action=='status':show(names);return
 if args.action=='plan':
  print(json.dumps(dict(collections=[dict(name=n,worker=worker_command(n),destination_folder=COLLECTIONS[n]['folder']) for n in names],policy='Existing catalogs and byte budgets preserved; verified files reused; source retries use bounded backoff'),indent=2));return
 if args.action=='discover':
  raise SystemExit(subprocess.call([sys.executable,str(FIG4/'scripts/discover_additional_references.py')]))
 if args.action=='prepare':
  failed=[]
  for name in names:
   if name not in ('normal_blood','brain','additional'):
    print(name,'uses its existing pinned manifest; no discovery or relocation performed');continue
   if (COLLECTIONS[name]['base']/'collection.sqlite').exists():
    print(name,'is already prepared and launched; saved destination and frozen manifest retained');continue
   script=FIG4/'scripts/prepare_additional_references.py' if name=='additional' else FIG4/'scripts/prepare_reference_expansion.py'
   cmd=[sys.executable,str(script)]
   if name!='additional':cmd+=['--collection',name]
   if args.destination:cmd+=['--destination',str(args.destination/COLLECTIONS[name]['folder'])]
   result=subprocess.run(cmd)
   if result.returncode:
    failed.append(name);print(name,'preparation did not finish; other collections will continue. Retry prepare for this collection.')
  if failed:raise SystemExit(2)
  return
 if args.action=='stop':
  saved=load(CONTROL/'supervisor.json',{});pid=saved.get('pid')
  if pid and str(Path(__file__).resolve()) in process_arguments(pid):os.kill(pid,signal.SIGTERM)
  else:
   for name in names:stop_worker(name)
  return
 args.refresh_workers=args.refresh_workers or args.action=='retry-failed'
 if args.foreground:supervise(args,names);return
 CONTROL.mkdir(exist_ok=True)
 saved=load(CONTROL/'supervisor.json',{});pid=saved.get('pid')
 if pid and str(Path(__file__).resolve()) in process_arguments(pid):
  if args.action=='retry-failed':write(CONTROL/'retry_requested.json',dict(at=now(),collections=names))
  print('Download supervisor already running, PID',pid,'; retry request recorded.' if args.action=='retry-failed' else '; it will resume automatically.');return
 cmd=[sys.executable,'-u',str(Path(__file__).resolve()),args.action,'--foreground','--interval',str(args.interval)]
 for name in names:cmd+=['--collection',name]
 if args.refresh_workers:cmd+=['--refresh-workers']
 if args.once:cmd+=['--once']
 log=CONTROL/'supervisor.log'
 with log.open('ab',buffering=0) as stream:
  child=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True,cwd=FIG4.parent)
 print('Started continuous download supervisor, PID',child.pid,'; log:',log,flush=True)

if __name__=='__main__':main()
