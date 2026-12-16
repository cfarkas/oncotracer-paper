#!/usr/bin/env python3
"""Reprocess CNS methylomes with reference-CpG restriction and bounded concurrency."""
import argparse,concurrent.futures,csv,datetime as dt,hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path
import pysam
from paper_data import PAPER
HERE=Path(__file__).resolve().parent
SOURCE=PAPER
WORK=PAPER
OUT=WORK/'analyses/Fig1/cns_corrected'
SAMPLES=['LocalStudy4a830837af728a1c','LocalStudy83a15a5ff7b6633c','LocalStudy64b2f616913a1491','LocalStudyedcb7f25ddedac4a','LocalStudya2d6a6a8276176f8','LocalStudy82fd026e552a04d5','LocalStudy20879c1ee3b8323a']
POLICY='hg38_reference_CpG_only_modkit_h_plus_m_v1'
MODKIT='LocalDisk66e19dbc80814b23/anaconda3/bin/modkit'
CONDA='LocalDisk66e19dbc80814b23/anaconda3/bin/conda'
REF=SOURCE.parent/'references/samurai_hg38/genome.fa'
MODEL=SOURCE.parent/'resources/sturgeon_models/general.zip'
HELPER=HERE/'runners/sturgeon_stream_cpg_locked.py'

def dump(path,obj):
 path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2)+'\n');tmp.replace(path)
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 return h.hexdigest()
def identity(path):
 p=Path(path).resolve();s=p.stat();return {'path':str(p),'size':s.st_size,'mtime_ns':s.st_mtime_ns,'inode':s.st_ino}
def run(cmd,log,env):
 print(time.strftime('%H:%M:%S'),log.parent.name,log.stem,'starting',flush=True)
 with log.open('w') as f:
  f.write('COMMAND '+json.dumps([str(x) for x in cmd])+'\n');f.flush();subprocess.run([str(x) for x in cmd],stdout=f,stderr=subprocess.STDOUT,env=env,cwd=HERE,check=True)

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--samples',nargs='+',choices=SAMPLES,default=SAMPLES);ap.add_argument('--workers',type=int,default=3);ap.add_argument('--threads',type=int,default=8);args=ap.parse_args()
 assert 1<=args.workers<=4 and 1<=args.threads<=16
 OUT.mkdir(parents=True,exist_ok=True);HELPER.parent.mkdir(exist_ok=True)
 if not HELPER.exists():raise FileNotFoundError('Missing preserved CpG conversion helper: '+str(HELPER))
 oldplan=json.loads((SOURCE/'analyses/Fig1/methylation/run_plan.json').read_text());old={(j['library_id'],j['model']):j for j in oldplan['commands']}
 model_sha=sha(MODEL);helper_sha=sha(HELPER);ref_id=identity(REF)
 env=dict(os.environ,OMP_NUM_THREADS=str(args.threads),OPENBLAS_NUM_THREADS=str(args.threads),MKL_NUM_THREADS=str(args.threads),CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1')
 def process(s):
  start=time.monotonic();dest=OUT/s;dest.mkdir(exist_ok=True);key='ONT:'+s;bam=SOURCE/'raw_data/ONT'/s/'modified_bam'/(s+'.mod.sorted.bam');oldjob=old[(key,'Sturgeon')]
  fp=dict(oldjob['fingerprint']);fp.update(input=identity(bam),model_sha256=model_sha,preprocess_helper_sha256=helper_sha,preprocessing_policy=POLICY,reference_fasta_identity=ref_id,threads=args.threads)
  job={'library_id':key,'model':'Sturgeon','domain':'CNS tumors','output':str(dest),'fingerprint':fp,'command':[sys.executable,str(Path(__file__)), '--samples',s,'--workers','1','--threads',str(args.threads)]}
  completed=dest/'completed.json';qc=dest/'qc_skipped.json'
  if completed.exists():
   r=json.loads(completed.read_text())
   if r['fingerprint']==fp and all(Path(f['path']).exists() and sha(f['path'])==f['sha256'] for f in r['prediction_files']):print(s,'verified corrected result reused',flush=True);return job
  if qc.exists() and json.loads(qc.read_text()).get('fingerprint')==fp:return job
  dump(dest/'running.json',{'pid':os.getpid(),'started_utc':dt.datetime.now(dt.timezone.utc).isoformat(),'fingerprint':fp})
  try:
   with pysam.AlignmentFile(str(bam),'rb',check_sq=False) as h:
    auto=sum(x.mapped for x in h.get_index_statistics() if x.contig in {'chr'+str(i) for i in range(1,23)})
   if auto==0:
    dump(qc,{'status':'not_assessable','reason':'No autosomal aligned reads; no interpretable CNS methylome','covered_probes':0,'fingerprint':fp});print(s,'not assessable: no autosomal alignments',flush=True);return job
   # Reuse only the separately audited native CpG LocalStudy83a15a5ff7b6633c result, not old unrestricted predictions.
   audited=PAPER/'analyses/Fig1/cns_email_audit_20261109/cpg_validation/LocalStudy83a15a5ff7b6633c'
   if s=='LocalStudy83a15a5ff7b6633c' and (audited/'validation_receipt.json').exists():
    receipt=json.loads((audited/'validation_receipt.json').read_text())
    assert receipt['original_job_fingerprint']['input']==fp['input'] and receipt['original_job_fingerprint']['model_sha256']==model_sha
    for f in receipt['sources']:
     if '/bed/' in f['path'] or '/predictions/' in f['path']:assert sha(f['path'])==f['sha256']
    shutil.copytree(audited/'bed',dest/'sturgeon_bed'/s,dirs_exist_ok=True);shutil.copytree(audited/'predictions',dest/'predictions'/s,dirs_exist_ok=True)
    dump(dest/'audited_result_reuse.json',receipt)
   else:
    olddest=Path(oldjob['output']);adjusted=olddest/'adjusted_bam'/(s+'.5hmC_as_5mC.mod.sorted.bam')
    if oldjob['fingerprint']['input']!=fp['input'] or not adjusted.exists():
     adjusted=dest/(s+'.5hmC_as_5mC.mod.sorted.bam')
     run([MODKIT,'adjust-mods',bam,adjusted,'--convert','h','m','--threads',args.threads],dest/'adjust.log',env)
     run(['LocalDisk66e19dbc80814b23/anaconda3/bin/samtools','index','-@',args.threads,adjusted],dest/'index.log',env)
    extractdir=dest/'modkit_extract'/s;extractdir.mkdir(parents=True,exist_ok=True);extract=extractdir/(s+'.modkit_extract.txt')
    # Completion receipt, not mere file existence, is required for reuse.
    er=dest/'extract_completed.json'
    if not (er.exists() and json.loads(er.read_text()).get('fingerprint')==fp and extract.exists() and extract.stat().st_size==json.loads(er.read_text())['bytes']):
     run([MODKIT,'extract','full',adjusted,extract,'--cpg','--reference',REF,'--threads',args.threads],dest/'extract.log',env)
     log=(dest/'extract.log').read_text();assert 'failed ~0 reads' in log,'No successful modkit extraction receipt'
     dump(er,{'fingerprint':fp,'bytes':extract.stat().st_size,'input_adjusted_bam':identity(adjusted),'command_policy':POLICY})
    beddir=dest/'sturgeon_bed'/s;bed= beddir/'merged_probes_methyl_calls.bed'
    run([CONDA,'run','--no-capture-output','-n','sturgeon_py39','python',HELPER,'inputtobed','-i',extractdir,'-o',beddir,'-s','modkit','--reference-genome','hg38'],dest/'inputtobed.log',env)
    with bed.open() as f:probes=sum(1 for _ in f)-1
    if probes<=0:
     dump(qc,{'status':'not_assessable','reason':'No observed Sturgeon CpGs after corrected extraction','covered_probes':0,'fingerprint':fp});print(s,'not assessable: zero observed CpGs',flush=True);return job
    run([CONDA,'run','--no-capture-output','-n','sturgeon_py39','sturgeon','predict','-i',beddir,'-o',dest/'predictions'/s,'--model-files',MODEL],dest/'predict.log',env)
   files=list((dest/'predictions').rglob('*.csv'));assert len(files)==1
   with files[0].open() as f:r=list(csv.DictReader(f))[0]
   top=max((k for k in r if k!='number_probes'),key=lambda k:float(r[k]));assert int(r['number_probes'])>0
   dump(completed,{'completed_utc':dt.datetime.now(dt.timezone.utc).isoformat(),'fingerprint':fp,'prediction_files':[{'path':str(f),'sha256':sha(f),'bytes':f.stat().st_size} for f in files],'top_class':top,'top_score':float(r[top]),'covered_probes':int(r['number_probes']),'interpretation':'Research model output; CpG-restricted input. Scores below 0.8 remain inconclusive.','elapsed_seconds':round(time.monotonic()-start,2)})
   print(s,'COMPLETE',top,f'{float(r[top]):.6f}',r['number_probes'],'probes',flush=True)
   (dest/'failed.json').unlink(missing_ok=True)
  except Exception as exc:
   dump(dest/'failed.json',{'error':str(exc),'fingerprint':fp});print(s,'FAILED',str(exc),flush=True)
  finally:(dest/'running.json').unlink(missing_ok=True)
  return job
 with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:jobs=list(pool.map(process,args.samples))
 dump(OUT/'run_plan.json',{'commands':jobs,'policy':POLICY,'threads_per_worker':args.threads,'workers':args.workers,'source_plan':str(SOURCE/'analyses/Fig1/methylation/run_plan.json')})
 failed=sum((Path(j['output'])/'failed.json').exists() for j in jobs)
 print('CNS correction finished:',len(jobs),'libraries;',failed,'failed;',sum((Path(j['output'])/'qc_skipped.json').exists() for j in jobs),'QC skips',flush=True)
 return 2 if failed else 0
if __name__=='__main__':sys.exit(main())
