#!/usr/bin/env python3
"""Attach to the authorized fresh raw-read benchmark; never duplicate it."""
import argparse,json,os,subprocess,time
from pathlib import Path
from paper_data import PAPER,PROV,write_json
CONTROL=Path(os.environ['BENCHMARK_CONTROL'])

def state():
 p=CONTROL/'queue-status.json';return json.loads(p.read_text()) if p.exists() else {'status':'queue_not_started'}
def completed():
 p=CONTROL/'launched.json'
 if not p.exists():return None
 launched=json.loads(p.read_text());manifest=Path(launched['recording']);run=json.loads(manifest.read_text());path=run.get('validation_status_path')
 if not path or not Path(path).exists():return None
 proof=json.loads(Path(path).read_text())
 if proof.get('status')!='all_study_outputs_validated':return None
 if proof.get('source_commit')!=launched.get('source_commit'):raise ValueError('Benchmark source and validation differ')
 write_json(PROV/'final-benchmark-validation.json',{'validated':True,'source_commit':launched['source_commit'],'recording':str(manifest),'validation_status_path':path,'release_receipt':str(CONTROL/'verified-release.json') if (CONTROL/'verified-release.json').exists() else None,'publication_status_path':str(Path(run['jobs'][0]['path']).parent/'control/publication_status.json')})
 return manifest

def main():
 p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group();g.add_argument('--wait',action='store_true');g.add_argument('--status',action='store_true');g.add_argument('--queue',action='store_true',help='Start the existing gated queue only if it is not already running');a=p.parse_args()
 if a.queue:
  active=subprocess.run(['systemctl','--user','is-active','--quiet','oncotracer-final-raw-benchmark-3-0.service']).returncode==0
  if not active and not (CONTROL/'launched.json').exists():
   subprocess.run(['systemd-run','--user','--unit=oncotracer-final-raw-benchmark-3-0','--property=Nice=10','--property=WorkingDirectory='+str(CONTROL),'/usr/bin/python3',str(CONTROL/'launch_after_release.py')],check=True)
 old=None
 while True:
  current=state();done=completed()
  if done:print('All three raw-read benchmark studies validated:',done);return
  message=json.dumps(current,sort_keys=True)
  if message!=old:print(message,flush=True);old=message
  if not a.wait:return
  if current.get('status') in ('blocked','validation_failed','interrupted_by_reboot','publication_blocked'):raise SystemExit('Existing benchmark queue is blocked: '+current.get('error','inspect queue-status.json'))
  time.sleep(30)
if __name__=='__main__':main()
