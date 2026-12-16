#!/usr/bin/env python3
"""Compare range / one-connection aria2 / segmented aria2 on the same public FASTQ.

Isolated test copies are bounded by --max-file-mib, verified and then removed.
The production collector must be stopped; its files/catalog are never modified.
"""
import argparse
import fcntl
import hashlib
import importlib
import json
import shutil
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from malignant_common import BASE, now, write_json, readonly
from aria2_transfer import Aria2Transfer, inspect_aria2
from resumable_transfer import ResumableTransfer, partial_bytes

download=importlib.import_module('02_download_malignant_collection')
core=download.core


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--probe-only',action='store_true')
    ap.add_argument('--aria2-executable',default='aria2c')
    ap.add_argument('--connections-per-file',type=int,default=4)
    ap.add_argument('--max-file-mib',type=int,default=64)
    ap.add_argument('--seconds',type=int,default=90,help='Per trial; an in-flight range may need up to 30 extra seconds to stop')
    ap.add_argument('--repeats',type=int,default=1)
    ap.add_argument('--methods',nargs='+',choices=['range','aria2-single','aria2-multi'],default=['range','aria2-single','aria2-multi'])
    ap.add_argument('--output',type=Path)
    args=ap.parse_args()
    if min(args.max_file_mib,args.seconds,args.repeats)<1 or not 1<=args.connections_per_file<=16:
        ap.error('Positive limits and 1..16 connections are required')
    info=inspect_aria2(args.aria2_executable)
    if args.probe_only:
        print(json.dumps(info,indent=2));return
    lock=(BASE/'.collector.lock').open('a')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:ap.error('Production collector is running; stop only that collector gracefully before comparing engines')
    manifest=json.loads((BASE/'download_manifest.json').read_text())
    choices=[f for f in manifest['files'] if f['kind']=='ENA_FASTQ' and f.get('publisher_md5') and 8*1024**2<=f['expected_bytes']<=args.max_file_mib*1024**2]
    if not choices:ap.error('No publisher-checksummed FASTQ within the requested test size; increase --max-file-mib')
    completed=set()
    if (BASE/'collection.sqlite').exists():
        with readonly(BASE/'collection.sqlite') as db:
            completed={r[0] for r in db.execute("SELECT url FROM files WHERE status IN ('downloaded','archived')")}
    choices.sort(key=lambda f:(f['url'] not in completed,abs(f['expected_bytes']-32*1024**2),f['url']))
    f=choices[0];sevenzip=shutil.which('7zz') or shutil.which('7z')
    if not sevenzip:ap.error('7-Zip is required for verified comparison')
    report=dict(started_at=now(),aria2=info,url=f['url'],source_bytes=f['expected_bytes'],
        publisher_md5=f['publisher_md5'],manifest_sha256=hashlib.sha256((BASE/'download_manifest.json').read_bytes()).hexdigest(),
        original_collection_untouched=True,production_collector_locked=True,
        temporary_payload_limit_per_trial=args.max_file_mib*1024**2,
        note='Small-file pilot, not an ISP bandwidth measurement or a whole-queue ETA. Test payloads are temporary duplicate copies, excluded from dataset budget; all reported complete rates include MD5/SHA256/7-Zip validation.',trials=[])
    output=args.output or BASE/'logs'/('download_benchmark_'+time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())+'.json')
    write_json(output,report)
    base_sha=core.sha
    for repeat in range(args.repeats):
        # Reverse order on alternating repeats to reduce a fixed order/cache bias.
        methods=args.methods if repeat%2==0 else list(reversed(args.methods))
        for method in methods:
            trial=dict(method=method,repeat=repeat+1,started_at=now())
            if method!='range' and not info['available']:
                trial.update(status='unavailable',error=info.get('error'));report['trials'].append(trial);write_json(output,report);continue
            print('Testing',method,f['url'],f['expected_bytes'],'bytes',flush=True)
            with tempfile.TemporaryDirectory(prefix='fig4_download_benchmark_') as temporary:
                root=Path(temporary);raw=root/'payload';raw.mkdir()
                core.BASE=root;core.ROOT=root;core.RAW=raw;core.DB=root/'collection.sqlite';core.STOP=threading.Event()
                download.BASE=root
                policy=SimpleNamespace(max_bytes=f['expected_bytes'],raw_dir=raw,workers=1,reserve_free_bytes=0,
                    unknown_file_reservation=f['expected_bytes'],series_file=None,clean_failed=True,archive_7z=True,
                    archive_threads=1,archive_level=1,archive_min_bytes=10*1024**2,archive_min_saving=.05,archive_limit=None,restore_archive=None)
                core.sha=base_sha
                core.initialize(policy);core.STORAGE=core.Storage(core,policy)
                entry=dict(f,relative_path=Path(f['relative_path']).name);target=raw/entry['relative_path']
                with core.connect() as db:
                    db.execute('INSERT INTO files VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                        (f['url'],f['accession'],f['sample'],f['title'],'{}',f['assay'],0,str(target),f['expected_bytes'],0,'queued',None,None,None,None,'',None))
                core.sha=download.PayloadVerifier(dict(files=[entry]),raw,sevenzip,core.STOP)
                options=dict(chunk_bytes=4*1024**2,chunk_retries=2,timeout=30)
                connections=1 if method=='aria2-single' else args.connections_per_file
                transfer=(ResumableTransfer(core,policy,**options) if method=='range' else
                    Aria2Transfer(core,policy,dict(files=[entry]),executable=info['executable'],connections=connections,**options))
                timer=threading.Timer(args.seconds,core.STOP.set);timer.daemon=True
                start=time.monotonic();timer.start()
                try:transfer.download_one(transfer.claim())
                except Exception as exc:trial['exception']=str(exc)
                finally:timer.cancel();timer.join()
                elapsed=time.monotonic()-start
                with core.connect() as db:state=dict(db.execute('SELECT * FROM files').fetchone())
                complete=state['status']=='downloaded'
                count=f['expected_bytes'] if complete else partial_bytes(state)
                trial.update(elapsed_seconds=round(elapsed,3),received_bytes=count,
                    status=state['status'],complete_and_verified=complete,error=state.get('error'),
                    mb_per_second=round(count/elapsed/1e6,4),connections=1 if method=='range' else connections)
                if complete:trial['sha256']=state['sha256']
                logs=list((root/'logs'/'aria2').glob('*.log')) if (root/'logs'/'aria2').exists() else []
                if logs:
                    saved=output.parent/(output.stem+'_'+method+'_'+str(repeat+1)+'.log')
                    shutil.copy2(logs[0],saved);trial['transport_log']=str(saved)
                trial['temporary_test_copies_removed']=True
            print(json.dumps(trial),flush=True)
            report['trials'].append(trial);write_json(output,report)
    successes=[r for r in report['trials'] if r.get('complete_and_verified')]
    report['finished_at']=now()
    report['fastest_verified_trial']=max(successes,key=lambda r:r['mb_per_second'])['method'] if successes else None
    report['recommendation_requires_queue_observation']=True
    write_json(output,report)
    print('Benchmark saved:',output,flush=True)


if __name__=='__main__':main()
