#!/usr/bin/env python3
"""Rerun native Sturgeon and MARLIN on the verified whole-library inputs.

These are actual fresh predictions, isolated from published results. A replay
confirms reproducibility; it is not evidence of improved CpG calling.
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import pandas as pd

BASE=Path(__file__).resolve().parents[1]
PAPER=BASE.parents[1]
OUT=BASE/'classifiers/full_native_replay'
MODEL=PAPER.parent/'resources/sturgeon_models/general.zip'
STURGEON='LocalDisk66e19dbc80814b23/anaconda3/envs/sturgeon_py39/bin/sturgeon'
MARLIN=PAPER/'scripts/lib/runners/run_ont_marlin_leukemia.sh'
ENV=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',RETICULATE_PYTHON='LocalDisk66e19dbc80814b23/anaconda3/envs/marlin/bin/python',RETICULATE_USE_MANAGED_VENV='no')


def stamp(path):
 path=Path(path).resolve();h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 return dict(path=str(path),bytes=path.stat().st_size,sha256=h.hexdigest())


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',choices=['all','Sturgeon','MARLIN'],default='all');args=p.parse_args()
 OUT.mkdir(parents=True,exist_ok=True)
 jobs=json.loads((PAPER/'analyses/Fig1/methylation/run_plan.json').read_text())['commands']
 rows=[]
 if args.model in ['all','Sturgeon']:
  chosen=[j for j in jobs if j['model']=='Sturgeon'];beddir=OUT/'sturgeon_inputs';beddir.mkdir(exist_ok=True);sources=[];skipped=[]
  for j in chosen:
   sid=j['library_id'].split(':',1)[1];src=Path(j['output'])/'sturgeon_bed'/sid/'merged_probes_methyl_calls.bed'
   if not src.exists():skipped.append(dict(sample=sid,model='Sturgeon',status='no_original_valid_input',source=j['output']));continue
   shutil.copy2(src,beddir/(sid+'.bed'));sources.append(stamp(src))
  dest=OUT/'Sturgeon';dest.mkdir(exist_ok=True);receipt=dest/'replay.json'
  fp=dict(model=stamp(MODEL),sources=sources,executable=stamp(STURGEON),script=stamp(__file__))
  if not receipt.exists():
   cmd=[STURGEON,'predict','-i',str(beddir),'-o',str(dest/'predictions'),'--model-files',str(MODEL)]
   with (dest/'predict.log').open('w') as log:subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,env=ENV,check=True)
   receipt.write_text(json.dumps(dict(inputs=fp,command=cmd,outputs=[stamp(p) for p in sorted((dest/'predictions').glob('*.csv'))]),indent=2)+'\n')
  else:
   old=json.loads(receipt.read_text())
   if old['inputs']!=fp or any(stamp(o['path'])!=o for o in old['outputs']):raise ValueError('Changed Sturgeon replay')
  for j in chosen:
   sid=j['library_id'].split(':',1)[1];new=list((dest/'predictions').glob(sid+'*.csv'))
   if not new:continue
   original=list((Path(j['output'])/'predictions').rglob('*.csv'))
   if len(new)!=1 or len(original)!=1:raise ValueError('Unexpected Sturgeon output count')
   a=pd.read_csv(original[0]).iloc[0];b=pd.read_csv(new[0]).iloc[0];classes=[k for k in a.index if k!='number_probes'];delta=max(abs(a[k]-b[k]) for k in classes);top=max(classes,key=lambda k:b[k]);match=delta<=1e-7 and a['number_probes']==b['number_probes']
   rows.append(dict(sample=sid,model='Sturgeon',status='reproduced' if match else 'changed_requires_review',top_class=top,top_score=float(b[top]),covered_probes=int(b['number_probes']),maximum_score_difference=float(delta),scope='whole-library native-input replay',prediction_file=str(new[0])))
  rows.extend(skipped)
 if args.model in ['all','MARLIN']:
  chosen=[j for j in jobs if j['model']=='MARLIN'];beds=[];sids=[]
  for j in chosen:
   sid=j['library_id'].split(':',1)[1];beds.append(Path(j['output'])/'marlin_bed'/(sid+'.marlin_input.bed'));sids.append(sid)
  dest=OUT/'MARLIN';dest.mkdir(exist_ok=True);receipt=dest/'replay.json'
  fp=dict(sources=[stamp(p) for p in beds],runner=stamp(MARLIN),script=stamp(__file__))
  if not receipt.exists():
   cmd=['bash',str(MARLIN),'--input',','.join(map(str,beds)),'--output',str(dest),'--sample-names',','.join(sids),'--threads','4','--cpu']
   with (dest/'runner.log').open('w') as log:subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,env=ENV,check=True)
   receipt.write_text(json.dumps(dict(inputs=fp,command=cmd,outputs=[stamp(p) for p in sorted((dest/'predictions').glob('*.tsv'))]),indent=2)+'\n')
  else:
   old=json.loads(receipt.read_text())
   if old['inputs']!=fp or any(stamp(o['path'])!=o for o in old['outputs']):raise ValueError('Changed MARLIN replay')
  new=pd.read_csv(dest/'predictions/predictions_ranked.tsv',sep='\t')
  for j,sid in zip(chosen,sids):
   old=pd.read_csv(Path(j['output'])/'predictions/predictions_ranked.tsv',sep='\t');a=old.set_index('class').score;b=new[new['sample']==sid].set_index('class').score
   if set(a.index)!=set(b.index):raise ValueError('MARLIN class mismatch')
   delta=float(abs(a-b).max());top=new[(new['sample']==sid)&(new['rank']==1)].iloc[0]
   rows.append(dict(sample=sid,model='MARLIN',status='reproduced' if delta<=1e-6 else 'changed_requires_review',top_class=top['class'],top_score=float(top.score),covered_probes=int(top.covered_probes),maximum_score_difference=delta,scope='whole-library native-input replay',prediction_file=str(dest/'predictions/predictions_ranked.tsv')))
 pd.DataFrame(rows).to_csv(BASE/'source_data'/('classifier_native_replay_'+args.model+'.tsv'),sep='\t',index=False)
 print(pd.DataFrame(rows).to_string(index=False),flush=True)
 if any(r['status']=='changed_requires_review' for r in rows):raise SystemExit(2)

if __name__=='__main__':main()
