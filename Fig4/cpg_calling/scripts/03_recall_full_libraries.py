#!/usr/bin/env python3
"""Rebasecall full original-library molecules into isolated candidate modBAMs.

This does not promote results, change original BAMs, or rewrite figure inputs.
The calling model and original read/parent identities are recorded. A shared
lr:hq index avoids repeatedly indexing the complete human reference.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import pysam

BASE=Path(__file__).resolve().parents[1]
PAPER=BASE.parents[1]
REF=PAPER/'oncotracer_outputs/Illumina_Fresh/reference/references/samurai_hg38/genome.fa'


def stamp(p,full=True):
 p=Path(p).resolve();st=p.stat();r=dict(path=str(p),bytes=st.st_size,mtime_ns=st.st_mtime_ns)
 if full:
  h=hashlib.sha256()
  with p.open('rb') as f:
   for b in iter(lambda:f.read(8388608),b''):h.update(b)
  r['sha256']=h.hexdigest()
 return r


def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--samples',nargs='+',required=True)
 p.add_argument('--label',required=True)
 p.add_argument('--model',type=Path,required=True)
 p.add_argument('--modified-model',type=Path,required=True)
 p.add_argument('--batchsize',type=int,default=0)
 p.add_argument('--device',default='cuda:0')
 p.add_argument('--plan',action='store_true')
 args=p.parse_args()
 if '/' in args.label or args.label.startswith('.'):p.error('Use a simple model label')
 with (BASE.parent/'source_data/library_inventory.tsv').open() as f:records={r['sample']:r for r in csv.DictReader(f,delimiter='\t')}
 if not set(args.samples)<=records.keys():p.error('Unknown sample')
 for m in [args.model,args.modified_model]:
  if not (m/'config.toml').exists():p.error('Missing local pinned model '+str(m))
 index=BASE/'inputs/hg38_lr_hq.mmi';index_receipt=index.with_suffix('.json')
 commands=[]
 for sid in args.samples:
  bam=Path(records[sid]['bam']);raw=bam.parents[1]/'pod5_pass';out=BASE/'full'/args.label/sid
  cmd=['dorado','basecaller',str(args.model.resolve()),str(raw.resolve()),'--recursive','--read-ids',str((out/'original_parent_read_ids.txt').resolve()),'--modified-bases-models',str(args.modified_model.resolve()),'--modified-bases-threshold','0','--emit-moves','--disable-read-splitting','--reference',str(index.resolve()),'--mm2-opts','-x lr:hq','--device',args.device,'--batchsize',str(args.batchsize)]
  commands.append(dict(sample=sid,original_bam=str(bam),raw=str(raw),output=str(out),command=cmd))
 if args.plan:print(json.dumps(commands,indent=2));return
 version=subprocess.run(['dorado','--version'],capture_output=True,text=True,check=True)
 version=(version.stdout+version.stderr).strip().splitlines()[-1]
 if version!='1.1.1+3c7eef9':raise RuntimeError('Dorado executable changed: '+version)
 env=dict(os.environ,OMP_NUM_THREADS='8',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
 index_fp=dict(reference=stamp(REF,False),preset='lr:hq',minimap2_version=subprocess.check_output(['minimap2','--version'],text=True).strip())
 if index_receipt.exists():
  receipt=json.loads(index_receipt.read_text())
  if receipt['inputs']!=index_fp or receipt['output']!=stamp(index):raise RuntimeError('Changed shared reference index')
 else:
  with (BASE/'logs/full_reference_index.log').open('w') as log:subprocess.run(['minimap2','-x','lr:hq','-t','8','-d',str(index),str(REF)],stdout=log,stderr=subprocess.STDOUT,check=True)
  index_receipt.write_text(json.dumps(dict(inputs=index_fp,output=stamp(index)),indent=2)+'\n')
 models=[stamp(f) for m in [args.model,args.modified_model] for f in sorted(m.rglob('*')) if f.is_file()]
 for job in commands:
  sid=job['sample'];out=Path(job['output']);out.mkdir(parents=True,exist_ok=True);bam=Path(job['original_bam']);raw=Path(job['raw']);receipt=out/'completed.json'
  source=dict(original_bam=stamp(bam,False),raw_files=[stamp(p,False) for p in sorted(raw.rglob('*.pod5'))],models=models,dorado_version=version,reference_index=stamp(index_receipt),command=job['command'],script=stamp(__file__))
  if receipt.exists():
   old=json.loads(receipt.read_text())
   if old['inputs']==source and all(stamp(o['path'])==o for o in old['outputs']):print(sid,'verified full-call cache',flush=True);continue
   raise RuntimeError('Changed completed full callset; preserve/audit '+sid)
  ids=set();n_records=0;n_child=0
  with pysam.AlignmentFile(bam) as reader:
   for r in reader:
    if r.is_secondary or r.is_supplementary:continue
    n_records+=1
    if r.has_tag('pi'):ids.add(r.get_tag('pi'));n_child+=1
    else:ids.add(r.query_name)
  read_ids=out/'original_parent_read_ids.txt';read_ids.write_text('\n'.join(sorted(ids))+'\n')
  started=time.time();(out/'running.json').write_text(json.dumps(dict(pid=os.getpid(),sample=sid,started_unix=started,inputs=source),indent=2)+'\n')
  unsorted=out/'candidate.unsorted.bam';target=out/(sid+'.candidate.mod.sorted.bam')
  print(sid,'full candidate calling',len(ids),'original molecules',flush=True)
  try:
   with unsorted.open('wb') as dest,(out/'dorado.log').open('w') as log:subprocess.run(job['command'],stdout=dest,stderr=log,env=env,check=True)
   subprocess.run(['samtools','sort','-@','8','-o',str(target),str(unsorted)],check=True,env=env)
   subprocess.run(['samtools','index','-@','8',str(target)],check=True,env=env)
   subprocess.run(['samtools','quickcheck',str(target)],check=True,env=env)
   emitted_ids=set()
   with pysam.AlignmentFile(target) as reader:
    for read in reader:
     if read.is_secondary or read.is_supplementary:continue
     if read.query_name in emitted_ids:raise RuntimeError('Duplicate candidate primary molecule')
     emitted_ids.add(read.query_name)
   emitted=len(emitted_ids)
   if emitted==0 or not emitted_ids<=ids:raise RuntimeError('Empty or unexpected candidate molecule IDs')
   missing=out/'requested_molecules_not_emitted.txt';missing.write_text('\n'.join(sorted(ids-emitted_ids))+'\n')
   value=dict(status='completed_candidate_not_promoted',sample=sid,inputs=source,original_primary_records=n_records,original_split_child_records=n_child,requested_raw_molecules=len(ids),emitted_primary_records=emitted,requested_molecules_not_emitted=len(ids-emitted_ids),molecule_identity_subset_verified=True,elapsed_seconds=round(time.time()-started,2),outputs=[stamp(target),stamp(str(target)+'.bai'),stamp(read_ids),stamp(missing)],scope='Whole original-library parent molecules, SUP/CpG callset; original data preserved',originals_modified=False)
   receipt.write_text(json.dumps(value,indent=2)+'\n');unsorted.unlink();print(sid,'completed candidate',emitted,'molecules',flush=True)
  finally:(out/'running.json').unlink(missing_ok=True)

if __name__=='__main__':main()
