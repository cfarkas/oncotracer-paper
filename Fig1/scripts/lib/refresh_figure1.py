#!/usr/bin/env python3
"""Refresh the single current Figure 1 when model receipts change; never overwrite a final benchmark figure."""
import fcntl,json,os,subprocess,sys,time,datetime as dt
from pathlib import Path
from paper_data import PAPER,PROV,write_json

def signature():
 plan_path=PAPER/'analyses/Fig1/methylation/run_plan.json'
 if not plan_path.exists():return (),[],''
 plan=json.loads(plan_path.read_text());state=[]
 for job in plan['commands']:
  for name in ['completed.json','failed.json','running.json']:
   f=Path(job['output'])/name
   if f.exists():s=f.stat();state.append((str(f),s.st_size,s.st_mtime_ns))
 unit=subprocess.run(['systemctl','--user','show','oncotracer-paper-methylation-20261109.service','--property=ActiveState','--value'],capture_output=True,text=True).stdout.strip()
 return (plan_path.stat().st_mtime_ns,tuple(state),unit),plan['commands'],unit

def main():
 previous,_,_=signature();status=PAPER/'analyses/Fig1/figure_refresh_status.json'
 write_json(status,{'status':'watching','figure':str(PAPER/'Fig1/Figure_1.pdf'),'started_utc':dt.datetime.now(dt.timezone.utc).isoformat()})
 while True:
  time.sleep(60)
  current,jobs,unit=signature()
  if current==previous and unit in ('active','activating'):continue
  with (PAPER/'analyses/Fig1/.reproduce.lock').open('a') as lock:
   try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BlockingIOError:continue
   profile=json.loads((PROV/'profiles.json').read_text());figure=json.loads((PROV/'figure.json').read_text())
   if profile['source_mode']!='current' or figure.get('final'):
    print('Figure source changed to final/benchmark; current-run refresher exits.',flush=True);return
   for script,extra in [('06_analyze_methylation.sh',['--source','current']),('07_make_figure1.sh',[]),('09_validate_figure1.sh',[])]:
    subprocess.run(['/bin/bash',str(PAPER/'scripts'/script),*extra],check=True)
   previous=current
   write_json(status,{'status':'refreshed','figure':str(PAPER/'Fig1/Figure_1.pdf'),'updated_utc':dt.datetime.now(dt.timezone.utc).isoformat(),'classifier_unit_state':unit})
   if unit not in ('active','activating'):
    print('Classifier run has ended; final current-run figure refreshed.',flush=True);return
if __name__=='__main__':main()
