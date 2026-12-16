#!/usr/bin/env python3
"""Run MARLIN and Sturgeon on explicit original ONT modBAMs, never FASTQ-derived methylation."""
import argparse,re,shutil,datetime as dt,fcntl,hashlib,itertools,json,os,shlex,subprocess,sys
from pathlib import Path
import pysam
from paper_data import PAPER,DATA,PROV,inventory,table,read_table,write_json,sha,stamp
from model_scope import eligible_ids
BASE=PAPER.parent;OUT=PAPER/'analyses/Fig1/methylation'

def identity(path):
 p=Path(path);s=p.stat();return {'path':str(p.resolve()),'size':s.st_size,'mtime_ns':s.st_mtime_ns,'inode':s.st_ino}
def inputs():
 rows=[]
 for item in inventory():
  if item['collection']!='ONT':continue
  candidates=list((PAPER/'raw_data/ONT'/item['sample']/'modified_bam').glob('*.bam'))
  row={'library_id':item['library_id'],'sample':item['sample'],'modbam':'','status':'missing_modbam','reason':'Original modBAM with MM/ML tags required','examined_alignments':0}
  if len(candidates)==1:
   f=candidates[0];row['modbam']=str(f.resolve())
   try:
    with pysam.AlignmentFile(str(f),'rb',check_sq=False) as h:
     if not h.has_index():row.update(status='missing_index',reason='Existing modBAM index required; raw inputs are not modified')
     elif 'chr1' not in h.references and '1' not in h.references:row.update(status='incompatible_reference',reason='hg38 chr1 not present')
     elif h.get_reference_length('chr1' if 'chr1' in h.references else '1')!=248956422:row.update(status='incompatible_reference',reason='chr1 length does not match hg38')
     else:
      tagged=False
      for read in itertools.islice(h.fetch(until_eof=True),10000):
       row['examined_alignments']+=1
       if read.has_tag('MM') and read.has_tag('ML') or read.has_tag('Mm') and read.has_tag('Ml'):tagged=True;break
      row.update(status='ready' if tagged else 'empty_modbam' if not row['examined_alignments'] else 'tags_not_detected',reason='' if tagged else 'No tagged reads found in the bounded inspection; not a negative methylation result')
   except (ValueError,OSError) as exc:row.update(status='invalid_modbam',reason=str(exc))
  elif len(candidates)>1:row.update(status='ambiguous_modbam',reason='More than one original modBAM; explicit identity resolution required')
  rows.append(row)
 return rows

def report_status(excluded):
 eligible={m:eligible_ids(m) for m in ['MARLIN','Sturgeon']}
 active=False
 lockfile=OUT/'.run.lock'
 if lockfile.exists():
  with lockfile.open('a') as lock:
   try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BlockingIOError:active=True
 path=OUT/'run_plan.json'
 if not path.exists():
  print('No run plan yet. Start/resume with: bash scripts/02_marlin_sturgeon.sh --all --threads 4');return
 plan=json.loads(path.read_text());rows={};completed=0;total=0
 for job in plan['commands']:
  if job['library_id'] in excluded:continue
  if job['library_id'] not in eligible[job['model']]:
   rows.setdefault(job['library_id'].partition(':')[2],{})[job['model']]='not applicable';continue
  total+=1;dest=Path(job['output']);receipt=dest/'completed.json'
  state='pending'
  if receipt.exists():
   r=json.loads(receipt.read_text());valid=r.get('fingerprint')==job['fingerprint'] and r.get('prediction_files') and all(Path(f['path']).exists() and sha(f['path'])==f['sha256'] for f in r['prediction_files'])
   state='complete' if valid else 'invalid receipt';completed+=bool(valid)
  elif (dest/'qc_skipped.json').exists():
   qc=json.loads((dest/'qc_skipped.json').read_text());state='no observed CpGs' if qc.get('fingerprint')==job['fingerprint'] else 'invalid QC receipt'
  elif (dest/'failed.json').exists():state='failed'
  elif (dest/'runner.log').exists():state='running' if active else 'interrupted'
  rows.setdefault(job['library_id'].partition(':')[2],{})[job['model']]=state
 for name in rows:
  for model in ['MARLIN','Sturgeon']:
   if 'ONT:'+name not in eligible[model]:rows[name][model]='not applicable'
 print(f'{len(rows)} included ONT libraries; {completed}/{total} model runs verified complete.')
 print(f'{"Sample":<39} {"MARLIN":<16} Sturgeon')
 for name,states in sorted(rows.items()):print(f'{name:<39} {states.get("MARLIN","not started"):<16} {states.get("Sturgeon","not started")}')
 print('Start/resume: bash scripts/02_marlin_sturgeon.sh --all --threads 4')
 print('Progress log:',OUT/'classifiers-20261109.log')


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan',action='store_true');p.add_argument('--status',action='store_true');p.add_argument('--threads',type=int,default=4);selection=p.add_mutually_exclusive_group();selection.add_argument('--all',action='store_true',help='Run eligible ONT classifiers: no MARLIN for CNS; Sturgeon restricted to CNS and excluded for blood/marrow/PBMCs');selection.add_argument('--samples',nargs='+',help='Exact included ONT library codes');a=p.parse_args()
 excluded={r['library_id'] for r in read_table(PAPER/'scripts/figure1_exclusions.tsv')}
 if a.status:
  report_status(excluded);return 0
 if a.threads<1:p.error('threads must be positive')
 OUT.mkdir(parents=True,exist_ok=True)
 subprocess.run([sys.executable,str(PAPER/'scripts/lib/install_tools.py'),'--check'],check=True)
 lock=(OUT/'.run.lock').open('a')
 try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 except BlockingIOError:
  if a.plan:
   print('An analysis is already active; retaining its command plan.');report_status(excluded);return 0
  print('An ONT methylome run is active. Waiting for it to finish before checking reusable outputs; no duplicate classifier jobs will be launched.',flush=True)
  fcntl.flock(lock,fcntl.LOCK_EX)
 rows=[r for r in inputs() if r['library_id'] not in excluded];table(OUT/'input_inventory.tsv',rows)
 if a.samples:
  unknown=set(a.samples)-{r['sample'] for r in rows}
  if unknown:p.error('Unknown library IDs: '+','.join(sorted(unknown)))
  rows=[r for r in rows if r['sample'] in a.samples]
 models={'MARLIN':BASE/'tools/MARLIN/MARLIN_realtime/files/marlin_v1.model.hdf5','Sturgeon':BASE/'resources/sturgeon_models/general.zip'}
 wrappers={'MARLIN':PAPER/'scripts/lib/runners/run_ont_marlin_leukemia.sh','Sturgeon':PAPER/'scripts/lib/runners/run_ont_sturgeon_samples.sh'}
 locks=json.loads((PAPER/'scripts/locks/tools.json').read_text());expected={str(BASE/x['relative_path']):x['sha256'] for x in locks['assets']}
 model_hashes={name:sha(path) for name,path in models.items()}
 for path,expected_sha in expected.items():
  if sha(path)!=expected_sha:raise ValueError('Model/probe asset changed since environment lock: '+path)
 previous_plan=json.loads((OUT/'run_plan.json').read_text()) if (OUT/'run_plan.json').exists() else {'commands':[]}
 previous={(j['library_id'],j['model']):j for j in previous_plan['commands']}
 commands=[];failures=[];domains={m:eligible_ids(m) for m in ['MARLIN','Sturgeon']}
 for row in rows:
  if row['status']!='ready':continue
  sid=row['sample'];bam=row['modbam'];sample_fingerprint=identity(bam)
  for model in ['MARLIN','Sturgeon']:
   if row['library_id'] not in domains[model]:continue
   fingerprint={'input':sample_fingerprint,'model_sha256':model_hashes[model],'runner_sha256':sha(wrappers[model]),'threads':a.threads,'reference_build':'hg38','hardware':'cpu','environment_lock_sha256':sha(PAPER/'scripts/locks'/('marlin-linux-64.explicit.txt' if model=='MARLIN' else 'sturgeon_py39-linux-64.explicit.txt')),'model_assets_manifest_sha256':sha(PAPER/'scripts/locks/tools.json')}
   if model=='Sturgeon':
    fingerprint['preprocess_helper_sha256']=sha(PAPER/'scripts/lib/sturgeon_stream.py')
    fingerprint['preprocessing_policy']='hg38_reference_CpG_only_modkit_h_plus_m_v1'
    fingerprint['reference_fasta_identity']=identity(BASE/'references/samurai_hg38/genome.fa')
   oldjob=previous.get((row['library_id'],model))
   scientific_keys=['input','model_sha256','threads','reference_build','hardware','environment_lock_sha256','model_assets_manifest_sha256']
   if model=='Sturgeon':scientific_keys += ['preprocessing_policy','reference_fasta_identity','preprocess_helper_sha256','runner_sha256']
   same_input=bool(oldjob) and all(oldjob['fingerprint'].get(k)==fingerprint.get(k) for k in scientific_keys)
   if same_input:
    oldqc=Path(oldjob['output'])/'qc_skipped.json'
    if oldqc.exists() and json.loads(oldqc.read_text()).get('fingerprint')==oldjob['fingerprint']:
     commands.append(oldjob);continue
    oldreceipt=Path(oldjob['output'])/'completed.json'
    if oldreceipt.exists():
     prior=json.loads(oldreceipt.read_text())
     if prior.get('fingerprint')==oldjob['fingerprint'] and prior.get('prediction_files') and all(Path(x['path']).exists() and sha(x['path'])==x['sha256'] for x in prior['prediction_files']):
      oldjob['historical_completed_output_retained']=True
      commands.append(oldjob);continue
   key=hashlib.sha256(json.dumps(fingerprint,sort_keys=True).encode()).hexdigest()[:16]
   dest=OUT/sid/model.lower()/key;receipt=dest/'completed.json'
   if model=='Sturgeon' and same_input and Path(oldjob['output'])!=dest:
    olddest=Path(oldjob['output']);extract=olddest/'modkit_extract'/sid/(sid+'.modkit_extract.txt');log=olddest/'logs'/(sid+'.modkit_extract.stderr.log')
    if extract.is_file() and log.is_file() and re.search(r'processed \d+ reads, \d+ rows, skipped ~\d+ reads, failed ~0 reads',log.read_text()):
     reused=[]
     for rel in [Path('modkit_extract')/sid/(sid+'.modkit_extract.txt'),Path('adjusted_bam')/(sid+'.5hmC_as_5mC.mod.sorted.bam'),Path('adjusted_bam')/(sid+'.5hmC_as_5mC.mod.sorted.bam.bai'),Path('logs')/(sid+'.modkit_extract.stderr.log'),Path('logs')/(sid+'.modkit_adjust_mods.stderr.log')]:
      src=olddest/rel;target=dest/rel
      if not src.is_file():continue
      target.parent.mkdir(parents=True,exist_ok=True)
      if not target.exists():shutil.copy2(src,target)
      reused.append({'source':identity(src),'destination':str(target)})
     write_json(dest/'reused_preprocessing.json',{'source_job':oldjob,'reused_files':reused,'verification':'Unchanged original modBAM and scientific inputs, plus completed zero-failure modkit extract log; copied scratch preserves original source files','streaming_parity':str(PROV/'sturgeon_stream_parity.json')})
   cmd=['bash',str(wrappers[model]),'--output',str(dest),'--threads',str(a.threads),'--cpu']
   if model=='MARLIN':cmd+=['--input',bam,'--sample-names',sid,'--model',str(models[model])]
   else:cmd+=['--modbams',bam,'--samples',sid,'--model-files',str(models[model])]
   commands.append({'library_id':row['library_id'],'model':model,'domain':'acute leukemia' if model=='MARLIN' else 'CNS tumors','output':str(dest),'command':cmd,'fingerprint':fingerprint})
 plan={'commands':commands,'inventory':rows,'model_scope':{'MARLIN':'Non-CNS ONT; blood/marrow, control comparators and explicitly flagged unresolved domains','Sturgeon':'Only documented CNS diagnoses; non-CNS and controls skipped'},'plan_only':a.plan,'failures':failures}
 write_json(OUT/'run_plan.json',plan)
 for job in ([] if a.plan else commands):
  model=job['model'];sid=job['library_id'].partition(':')[2];fingerprint=job['fingerprint'];sample_fingerprint=fingerprint['input'];bam=sample_fingerprint['path'];dest=Path(job['output']);receipt=dest/'completed.json';cmd=job['command']
  if receipt.exists():
   old=json.loads(receipt.read_text())
   if old.get('fingerprint')==fingerprint and all(Path(f['path']).exists() and sha(f['path'])==f['sha256'] for f in old.get('prediction_files',[])) and old.get('prediction_files'):
    print(sid,model,'verified completed prediction reused',flush=True);continue
  if (dest/'qc_skipped.json').exists() and json.loads((dest/'qc_skipped.json').read_text()).get('fingerprint')==fingerprint:
   print(sid,model,'verified zero-CpG QC result reused',flush=True);continue
  if job['library_id'] not in eligible_ids(model):
   print(sid,model,'skipped: sample outside the configured clinical/specimen domain',flush=True);continue
  dest.mkdir(parents=True,exist_ok=True)
  write_json(dest/'running.json',{'pid':os.getpid(),'started_utc':dt.datetime.now(dt.timezone.utc).isoformat()})
  print(sid,model,'starting:',shlex.join(cmd),flush=True)
  env=dict(os.environ,OMP_NUM_THREADS=str(a.threads),OPENBLAS_NUM_THREADS=str(a.threads),MKL_NUM_THREADS=str(a.threads),TF_NUM_INTRAOP_THREADS=str(a.threads),TF_NUM_INTEROP_THREADS='1',CUDA_VISIBLE_DEVICES='')
  with (dest/'runner.log').open('a') as log:result=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,env=env)
  (dest/'running.json').unlink(missing_ok=True)
  if result.returncode==0 and model=='Sturgeon' and (dest/'qc'/(sid+'.no_observed_cpgs.json')).exists():
   qc=json.loads((dest/'qc'/(sid+'.no_observed_cpgs.json')).read_text())
   write_json(dest/'qc_skipped.json',{'fingerprint':fingerprint,'status':'not_assessable','covered_probes':0,'reason':qc['reason']})
   print(sid,model,'not assessable: zero observed CpGs; no class assigned',flush=True);continue
  paths=sorted((dest/'predictions').rglob('*.tsv' if model=='MARLIN' else '*.csv'))
  if result.returncode or not paths or identity(bam)!=sample_fingerprint:
   write_json(dest/'failed.json',{'returncode':result.returncode,'reason':'Runner failed, no predictions, or input changed'})
   failures.append({'sample':sid,'model':model,'returncode':result.returncode,'reason':'Runner failed, no predictions, or input changed','log':str(dest/'runner.log')});print(sid,model,'FAILED; see',dest/'runner.log',flush=True);continue
  write_json(receipt,{'completed_utc':dt.datetime.now(dt.timezone.utc).isoformat(),'fingerprint':fingerprint,'prediction_files':[stamp(f) for f in paths],'interpretation':'Exploratory model output; domain suitability and probe coverage must be assessed independently of pathology.'})
  print(sid,model,'complete',flush=True)
 write_json(OUT/'run_plan.json',{'commands':commands,'inventory':rows,'model_scope':{'MARLIN':'Non-CNS ONT; blood/marrow, control comparators and explicitly flagged unresolved domains','Sturgeon':'Only documented CNS diagnoses; non-CNS and controls skipped'},'plan_only':a.plan,'failures':failures})
 print('ONT inventory:',len(rows),'| ready modBAMs:',sum(r['status']=='ready' for r in rows),'| commands:',len(commands),'| plan only:',a.plan,flush=True)
 if failures:return 2
 return 0
if __name__=='__main__':sys.exit(main())
