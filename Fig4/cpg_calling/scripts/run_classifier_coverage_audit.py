#!/usr/bin/env python3
"""Orchestrate read-only feature-coverage audits for finalized planned libraries."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,sys
BASE=Path(__file__).resolve().parents[1];SCRIPTS=BASE/'scripts'

def stamp(path):
 path=Path(path).resolve();digest=hashlib.sha256()
 with path.open('rb') as handle:
  for block in iter(lambda:handle.read(8388608),b''):digest.update(block)
 return dict(path=str(path),bytes=path.stat().st_size,sha256=digest.hexdigest())

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--require-complete',action='store_true');p.add_argument('--check-inputs',action='store_true');p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 plan_path=BASE/'inputs/full_candidate_plan.json';plan=json.loads(plan_path.read_text());label=plan['caller_label'];samples=[];pending=[]
 if label!='dorado_sup52_cpg_v2' or len(plan['samples'])!=8 or len(set(plan['samples']))!=8:raise ValueError('Unexpected planned caller/sample set')
 if not a.out.resolve().is_relative_to((BASE/'classifier_coverage_audit').resolve()):raise ValueError('Audit output namespace required')
 for sid in plan['samples']:
  full=BASE/'full'/label/sid;classifier=BASE/'classifiers'/label/sid/'classification.json'
  required=[full/'completed.json',full/'full_cpg_counts/comparison.json',full/'full_cpg_counts/original/counting.json',full/'full_cpg_counts/candidate/counting.json',classifier]
  if not all(path.exists() for path in required):pending.append(sid);continue
  completed=json.loads(required[0].read_text());classified=json.loads(classifier.read_text())
  if completed['status']!='completed_candidate_not_promoted' or completed['sample']!=sid or classified['comparison']['sample']!=sid:raise ValueError('Unexpected candidate state or identity '+sid)
  samples.append(sid)
 if a.require_complete and pending:raise RuntimeError('Full descriptive report requires all planned candidates; pending: '+', '.join(pending))
 if not samples:raise RuntimeError('No complete candidates')
 if a.check_inputs:print(json.dumps(dict(samples=samples,pending=pending),indent=2));return
 commands=[[sys.executable,str(SCRIPTS/'audit_classifier_coverage.py'),'--samples',*samples,'--out',str(a.out.resolve())]]
 for sid in samples:
  record=json.loads((BASE/'classifiers'/label/sid/'classification.json').read_text())
  if record['comparison']['model']=='MARLIN':commands.append([sys.executable,str(SCRIPTS/'audit_marlin_common_cpg_qc.py'),'--sample',sid,'--out',str((a.out/'common_qc').resolve())])
 commands.append([sys.executable,str(SCRIPTS/'summarize_classifier_coverage_audit.py'),'--root',str(a.out.resolve())])
 environment=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
 if a.out.exists() and any(a.out.iterdir()):
  workflow=a.out/'workflow.json'
  if not workflow.exists():raise RuntimeError('Preserve this existing partial/manual report and use a new --out directory')
  previous=json.loads(workflow.read_text())
  if previous['status']!='completed_descriptive_audit':raise RuntimeError('Existing workflow is not a completed descriptive audit')
  if previous['audited_samples']!=samples or previous['pending_samples']!=pending:raise RuntimeError('Completed sample set changed; preserve prior report and use a new --out directory')
  def verify(item):
   actual=stamp(item['path'])
   if any(actual[k]!=item[k] for k in ['path','bytes','sha256']):raise RuntimeError('Changed audit input/output: '+item['path'])
  for item in [previous['script'],previous['plan'],previous['report']]+previous['helpers']:verify(item)
  report=json.loads((a.out/'report.json').read_text())
  for item in report['inputs']+report['outputs']:verify(item)
  audit=json.loads((a.out/'audit.json').read_text())
  for item in audit['inputs']+audit['outputs']:verify(item)
  for path in (a.out/'common_qc').glob('*_common_qc.json'):
   common=json.loads(path.read_text())
   for item in common['inputs']+[common['output']]:verify(item)
  print('Existing descriptive audit verified unchanged:',a.out.resolve());return
 for command in commands:subprocess.run(command,check=True,env=environment)
 result=dict(status='completed_descriptive_audit',planned_samples=plan['samples'],audited_samples=samples,pending_samples=pending,all_planned_samples_complete=not pending,
  command_type='Existing outputs only; no raw calling, classifier inference, model training, figure changes or selection-gate changes',commands=commands,
  script=stamp(__file__),plan=stamp(plan_path),helpers=[stamp(SCRIPTS/name) for name in ['audit_classifier_coverage.py','audit_marlin_common_cpg_qc.py','summarize_classifier_coverage_audit.py']],report=stamp(a.out/'report.json'))
 (a.out/'workflow.json').write_text(json.dumps(result,indent=2)+'\n');print('Completed descriptive report:',a.out.resolve())
if __name__=='__main__':main()
