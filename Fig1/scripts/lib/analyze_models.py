#!/usr/bin/env python3
"""Collect verified model outputs without substituting predictions for pathology."""
import argparse,collections,csv,json,math,os
from pathlib import Path
import numpy as np
from paper_data import PAPER,DATA,PROV,read_table,table,write_json,sha,stamp
from model_scope import model_eligible,exclusion_reason,sturgeon_eligible

def main():
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--source',choices=['current','benchmark'],default='current');args=parser.parse_args()
 meta={r['library_id']:r for r in read_table(DATA/'library_metadata.tsv')};root=PAPER/'analyses/Fig1/methylation';plan=json.loads((root/'run_plan.json').read_text()) if (root/'run_plan.json').exists() else {'commands':[]}
 scores=[];status=[];beds=[];inputs=[]
 input_rows=read_table(root/'input_inventory.tsv') if (root/'input_inventory.tsv').exists() else []
 ont_inputs={r['library_id']:r for r in input_rows}
 for cmd in plan['commands']:
  key=cmd['library_id']
  if key not in meta:continue
  dest=Path(cmd['output']);receipt=dest/'completed.json';model=cmd['model'];dx=meta[key]['clinical_diagnosis'].lower()
  if meta[key]['collection']!='ONT' or key not in ont_inputs:raise ValueError('Methylome input is not an inventoried ONT library: '+key)
  modbam=cmd['fingerprint']['input']['path']
  if Path(modbam).resolve()!=Path(ont_inputs[key]['modbam']).resolve():raise ValueError('Methylome input differs from original ONT modBAM: '+key)
  scope='control_comparator' if meta[key]['analysis_role']=='control' else 'compatible_disease_family' if ('leukemia' in dx if model=='MARLIN' else sturgeon_eligible(meta[key])) else 'outside_or_unresolved_model_domain'
  s={'library_id':key,'model':model,'model_domain':cmd['domain'],'sample_domain':scope,'status':'pending','covered_probes':'','top_class':'','top_score':'','interpretation':'Model output is not pathology confirmation','input_technology':'ONT','original_modbam':modbam}
  if not model_eligible(meta[key],model):
   s.update(status='not_applicable',interpretation=exclusion_reason(meta[key],model));status.append(s);continue
  if (dest/'qc_skipped.json').exists():
   qc=json.loads((dest/'qc_skipped.json').read_text())
   if qc.get('fingerprint')!=cmd['fingerprint']:raise ValueError('QC receipt fingerprint mismatch: '+key)
   s.update(status='not_assessable_no_CpGs',interpretation=qc['reason']);status.append(s);inputs.append(stamp(dest/'qc_skipped.json'));continue
  if not receipt.exists():
   if (dest/'failed.json').exists():s['status']='failed'
   elif (dest/'running.json').exists():
    running=json.loads((dest/'running.json').read_text())
    try:os.kill(int(running['pid']),0);s['status']='running'
    except (ProcessLookupError,KeyError,ValueError):s['status']='interrupted'
   elif (dest/'runner.log').exists():s['status']='interrupted'
   status.append(s);continue
  r=json.loads(receipt.read_text())
  if r.get('fingerprint')!=cmd['fingerprint']:raise ValueError('Model input identity changed: '+key)
  for f in r['prediction_files']:
   if sha(f['path'])!=f['sha256']:raise ValueError('Prediction checksum mismatch: '+f['path'])
  inputs.append(stamp(receipt));s['status']='completed'
  if model=='MARLIN':
   rows=read_table(dest/'predictions/predictions_ranked.tsv');rows=[v for v in rows if v['sample']==key.partition(':')[2]]
   for v in rows:scores.append({'library_id':key,'model':model,'class':v['class'],'score':float(v['score']),'covered_probes':int(v['covered_probes']),'sample_domain':scope})
   bed=dest/'marlin_bed'/f"{key.partition(':')[2]}.marlin_input.bed"
   if bed.exists():beds.append((key,bed))
  else:
   files=sorted((dest/'predictions').rglob('*.csv'))
   if len(files)!=1:raise ValueError('Expected one locked Sturgeon model output for '+key)
   rows=read_table(files[0],',')
   if len(rows)!=1:raise ValueError('Unexpected Sturgeon prediction dimensions')
   v=rows[0]
   for c,value in v.items():
    if c!='number_probes':scores.append({'library_id':key,'model':model,'class':c,'score':float(value),'covered_probes':int(v['number_probes']),'sample_domain':scope})
  own=[v for v in scores if v['library_id']==key and v['model']==model]
  if not own:raise ValueError('No class scores: '+key)
  top=max(own,key=lambda v:v['score']);s.update(covered_probes=top['covered_probes'],top_class=top['class'],top_score=top['score'])
  if model=='MARLIN' and top['covered_probes']<1000:s['interpretation']='Below the MARLIN runner 1000-probe warning threshold; exploratory output only'
  status.append(s)
 from paper_data import paper_cohort
 added=paper_cohort.completed(PAPER)
 if added:
  p=paper_cohort.folder(PAPER)/'clinical_sources.json'
  record=json.loads(p.read_text());inputs.append(stamp(p))
  for dest,role,fields in [(status,'fig1_methylation_status',['library_id','model','model_domain','sample_domain','status','covered_probes','top_class','top_score','interpretation','input_technology','original_modbam']),
                            (scores,'fig1_class_scores',['library_id','model','class','score','covered_probes','sample_domain'])]:
   source=record['roles'][role]
   if sha(source['path'])!=source['sha256']:raise ValueError('Changed native '+role)
   dest.extend({key:r[key] for key in fields} for r in read_table(source['path']) if r['library_id'].partition(':')[2] in added)
 present={(r['library_id'],r['model']) for r in status}
 for key,m in meta.items():
  if m['collection']!='ONT':continue
  for model,domain in [('MARLIN','acute leukemia'),('Sturgeon','CNS tumors')]:
   if (key,model) not in present:
    inp=ont_inputs.get(key,{})
    status.append({'library_id':key,'model':model,'model_domain':domain,'sample_domain':'outside_or_unresolved_model_domain','status':'not_applicable' if not model_eligible(m,model) else 'not_started' if inp.get('status')=='ready' else 'input_unavailable','covered_probes':'','top_class':'','top_score':'','interpretation':exclusion_reason(m,model) if not model_eligible(m,model) else inp.get('reason','Model run not started'),'input_technology':'ONT','original_modbam':inp.get('modbam','')})
 table(DATA/'methylation_status.tsv',status,fields=['library_id','model','model_domain','sample_domain','status','covered_probes','top_class','top_score','interpretation','input_technology','original_modbam'])
 table(DATA/'methylation_class_scores.tsv',scores,fields=['library_id','model','class','score','covered_probes','sample_domain'])
 indexed={(r['library_id'],r['model']):r for r in status};wide=[]
 for key,m in meta.items():
  if m['collection']!='ONT':continue
  entry={'library_id':key,'sample':m['sample'],'clinical_diagnosis':m['clinical_diagnosis'],'analysis_role':m['analysis_role'],'methylome_input_technology':'ONT'}
  for model in ['MARLIN','Sturgeon']:
   r=indexed[(key,model)]
   for field in ['status','top_class','top_score','covered_probes','sample_domain','interpretation']:
    entry[model+'_'+field]=r[field]
  wide.append(entry)
 table(DATA/'ont_methylome_calls.tsv',wide)

 write_json(PROV/'model_analysis.json',{'model_status_counts':dict(collections.Counter(r['status'] for r in status)),'methylation_inputs':inputs,'PCA':'omitted at user request: insufficient sample number','methylome_input_technology':'ONT only, including libraries with a recorded Illumina counterpart','pathology':'Model predictions do not replace independent clinical diagnoses.'})
 print('Model analyses:',dict(collections.Counter(r['status'] for r in status)))
if __name__=='__main__':main()
