#!/usr/bin/env python3
"""Recover only the verified FFPE presentation after explicit user approval."""
import argparse, fcntl, hashlib, json, os, shutil, signal, subprocess, time
from pathlib import Path
from frozen_oncotracer import frozen_runtime
PAPER=Path(__file__).resolve().parents[3]
OUT=PAPER/'analyses/Fig1/oncotracer_native_20261110'
LIVE=PAPER/'oncotracer_outputs/Illumina_FFPE/results'
PROVENANCE=PAPER/'run_settings/oncotracer-candidate-dc773e2/native-provenance.json'
PID=2766138
START='353071562'
BINARY_SHA='a3bc859fbae5cd6db046ce998b2353710710d2ebceffd5fe947273d135cdb744'
def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda:handle.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply',action='store_true',help='Use only after approval to stop the recorded finalization process')
    args=parser.parse_args()
    preview=json.loads((OUT/'ffpe_finalization_preview.json').read_text())
    assert preview['status']=='passed' and preview['source_files_modified'] is False
    _, binary = frozen_runtime(PROVENANCE)
    assert digest(binary)==BINARY_SHA
    summary=LIVE/'06_workflow_summary/workflow_summary.json'
    state=json.loads(summary.read_text())
    assert all(state[k]=='complete' for k in ['workflow_status','cna_status','variant_status','cna_classifier_status'])
    assert len(state['completed_samples'])==len(state['variant_completed_samples'])==26
    assert not state['failed_samples'] and not state['variant_failed_samples']
    manifest=LIVE/'06_workflow_summary/native_run_manifest.json';saved=json.loads(manifest.read_text())
    assert saved['workflow_status']=='complete'
    expected={row['path']:row['sha256'] for row in saved['files']}
    expected[str(manifest.relative_to(LIVE))]=digest(manifest)
    for name,sha in expected.items():assert digest(LIVE/name)==sha,name
    proc=Path('/proc')/str(PID)
    alive=proc.exists()
    if alive:
        assert (proc/'stat').read_text().rsplit(')',1)[1].split()[19]==START,'PID identity changed'
        command=(proc/'cmdline').read_bytes().replace(b'\x00',b' ').decode()
        assert 'artifacts-395f2e3/oncotracer run --config' in command and 'Illumina_FFPE/config/run.yml' in command
        assert not (proc/'task'/str(PID)/'children').read_text().strip(),'Analysis subprocesses remain'
        assert len(list((proc/'task').iterdir()))==1,'Unexpected active worker threads'
    if not args.apply:
        print(json.dumps(dict(status='ready',analysis_samples_complete=26,verified_manifest_files=len(expected),live_pid=PID if alive else None,dashboard_seconds_measured=preview['elapsed_seconds'],command=[str(binary),'results','--outdir',str(LIVE)]),indent=2));return
    recovery=OUT/'ffpe_finalization_recovery';recovery.mkdir(exist_ok=False)
    for name in expected:
        target=recovery/'original'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(LIVE/name,target)
    for name in preview['files']:
        source=LIVE/name
        if source.exists():
            target=recovery/'previous_presentation'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
    receipt=dict(status='running',started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),prior_process=PID if alive else None,prior_recorded_job='Interrupted only during presentation finalization; original process exit is retained, not relabeled as success.',scientific_sha256=expected,binary_sha256=BINARY_SHA)
    path=recovery/'receipt.json'
    def save():path.write_text(json.dumps(receipt,indent=2)+'\n')
    save();start=time.time()
    try:
        if alive:
            os.kill(PID,signal.SIGTERM)
            deadline=time.monotonic()+20
            while proc.exists() and time.monotonic()<deadline:time.sleep(.2)
            assert not proc.exists(),'Original process did not stop; no force kill attempted'
        cmd=['/usr/bin/python3',str(binary),'results','--outdir',str(LIVE)]
        with (recovery/'dashboard.log').open('w') as log:
            result=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
        receipt['command']=cmd;receipt['returncode']=result.returncode
        assert result.returncode==0,'Dashboard refresh failed; see dashboard.log'
        for name,sha in expected.items():assert digest(LIVE/name)==sha,'Scientific file changed: '+name
        catalog=json.loads((LIVE/'06_workflow_summary/results_catalog.json').read_text())
        assert catalog['workflow_status']=='complete'
        receipt.update(status='passed',elapsed_seconds=time.time()-start,scientific_files_unchanged=True,presentation_files={name:digest(LIVE/name) for name in preview['files']},finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    except BaseException as error:
        receipt.update(status='failed',error=str(error),elapsed_seconds=time.time()-start);raise
    finally:save()
    print(json.dumps({k:v for k,v in receipt.items() if k not in {'scientific_sha256','presentation_files'}},indent=2))
if __name__=='__main__':main()
