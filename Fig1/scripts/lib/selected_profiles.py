#!/usr/bin/env python3
"""Select CNA profiles for all study rows, preferring exactly paired Illumina."""
import argparse,collections,datetime as dt
from pathlib import Path
import numpy as np
from paper_data import PAPER,DATA,PROV,read_table,table,write_json,stamp,profile_from_bed,sha
import json

def prepare(source, native_rescue=None):
 rows=read_table(DATA/'figure_row_metadata.tsv');raw={r['library_id']:r for r in read_table(DATA/'cna_summary.tsv')}
 if {r['source_mode'] for r in rows}!={source}:raise ValueError('CNA source mode mismatch')
 primary=np.load(DATA/'genome_profiles.npz',allow_pickle=False);broad=np.load(DATA/'ont_broad_profiles.npz',allow_pickle=False)
 pidx={x:i for i,x in enumerate(primary['library_id'])};bidx={x:i for i,x in enumerate(broad['library_id'])}
 bstatus={r['library_id']:r for r in read_table(DATA/'ont_broad_summary.tsv')};all_events=read_table(DATA/'accepted_cna_events.tsv')
 fallback_path=PAPER/'analyses/Fig1/ichorcna_fallback/summary.tsv'
 fallback={r['library_id']:r for r in read_table(fallback_path)} if fallback_path.exists() and source=='current' else {}
 if native_rescue:
  fallback_path=Path(native_rescue)/'summary.json'
  native=json.loads(fallback_path.read_text())
  fallback={}
  for record in native['samples']:
   if record['status']!='assessable_coarse_relative_profile':continue
   receipt=Path(native_rescue)/record['sample']/'receipt.json';proof=json.loads(receipt.read_text())
   if proof['result']['status']!=record['status'] or not proof['result']['second_resolution_QC']['passed']:raise ValueError('Native rescue assessment mismatch')
   for rel,digest in proof['outputs'].items():
    if sha(receipt.parent/rel)!=digest:raise ValueError('Native rescue output changed: '+rel)
   b=Path(proof['fingerprint']['bam']['path']);stat=b.stat()
   if dict(path=str(b.resolve()),size=stat.st_size,mtime_ns=stat.st_mtime_ns)!=proof['fingerprint']['bam']:raise ValueError('Native rescue source BAM changed')
   fallback['ONT:'+record['sample']]=dict(record,assessment='assessable',role='native_fallback',receipt=str(receipt),native_proof=proof)
 windows=read_table(DATA/'genome_windows.tsv')
 for w in windows:
  for k in ['window','start_0based','end_0based']:w[k]=int(w[k])
 offsets={}
 for i,w in enumerate(windows):offsets.setdefault(w['chrom'],i)
 fallback_inputs=[]
 if fallback:fallback_inputs.append(stamp(fallback_path))
 matrix=[];summary=[];events=[]
 for r in rows:
  key=r['library_id'];selected=r['selected_library_id'];a=raw[selected];valid=a['assessment']=='assessable'
  ont=r['ont_library_id'];status=bstatus.get(ont,{}).get('status','not_applicable')
  f=fallback.get(selected,{})
  rescued=not valid and f.get('assessment')=='assessable' and f.get('role') in {'CNS_fallback','native_fallback'}
  if rescued and not native_rescue:
   receipt=json.loads(Path(f['receipt']).read_text())
   if receipt['assessment']!='assessable_coarse_relative_profile' or not receipt['second_resolution_QC']['passed']:raise ValueError('Unverified ichorCNA fallback')
   for item in receipt['inputs']+receipt['outputs']+[receipt['input_status'],receipt['script']]:
    if sha(item['path'])!=item['sha256']:raise ValueError('Changed fallback evidence: '+item['path'])
   if not receipt['policy']['second_resolution_required_for_figure_fallback']:raise ValueError('Missing resolution check')
   fallback_inputs.extend([stamp(f['receipt'])]+receipt['inputs']+receipt['outputs']+[receipt['input_status']])
  if rescued and native_rescue:fallback_inputs.append(stamp(f['receipt']))
  if valid:values=primary['log2'][pidx[selected]];profile_source='refined_50kb'
  elif rescued:
   values=profile_from_bed(f['profile_bed'],windows,offsets);profile_source='ichorcna_500kb'
  elif selected.startswith('ONT:') and status=='experimental_screen_available':
   values=broad['log2'][bidx[selected]];profile_source='exploratory_chromosome_arm'
  else:values=np.full(primary['log2'].shape[1],np.nan);profile_source='unavailable'
  retained=[e for e in all_events if e['library_id']==selected]
  if not valid and retained:raise ValueError('Unassessable selected library has retained calls')
  events.extend({'library_id':key,'source_library_id':selected,'sample':e['sample'],'state':e['state'],'chrom':e['chrom'],
   'start':e['start_1based'],'end':e['end_1based'],'mean_log2':e['mean_log2'],'size_mb':e['size_mb']} for e in retained)
  if rescued:
   new_events=read_table(f['events_tsv'])
   if len(new_events)!=int(f['accepted_events']):raise ValueError('Fallback event count mismatch')
   events.extend(dict(library_id=key,source_library_id=selected,**{k:e[k] for k in ['sample','state','chrom','start','end','mean_log2','size_mb']}) for e in new_events)
  summary.append(dict(r,sequencing_technology='ONT' if selected.startswith('ONT:') else 'Illumina',profile_source=profile_source,
   primary_cna_assessment=a['assessment'],final_cna_assessment='assessable' if valid or rescued else 'not_assessable',assessment_reason=f['reason'] if rescued else a.get('assessment_reason',''),red_not_assessable_flag=int(not(valid or rescued)),
   ichorcna_fallback_receipt=f['receipt'] if rescued else '',
   accepted_events=len(retained) if valid else int(f['accepted_events']) if rescued else '',original_ont_primary_assessment=raw[ont]['assessment'] if ont else 'not_applicable',
   ont_broad_screen_status=status,methylome_input_technology='ONT' if ont else 'Not assayed'))
  matrix.append(values)
 table(DATA/'selected_cna_summary.tsv',summary)
 table(DATA/'selected_cna_events.tsv',events,fields=['library_id','source_library_id','sample','state','chrom','start','end','mean_log2','size_mb'])
 np.savez_compressed(DATA/'selected_cna_profiles.npz',log2=np.asarray(matrix,dtype=np.float32),library_id=np.array([r['library_id'] for r in rows]),source_library_id=np.array([r['selected_library_id'] for r in rows]))
 write_json(PROV/'selected_profiles.json',{'created_utc':dt.datetime.now(dt.timezone.utc).isoformat(),'source_mode':source,
  'selection':'All FFPE and unpaired Illumina rows use their own libraries; exact paired rows use Illumina CNA and depth; remaining ONT rows use ONT.',
  'red_flag':'Final selected-method eligibility; failed primary calls stay missing in primary tables. A verified coarse relative fallback can be displayed separately.',
  'selected_technology_counts':dict(collections.Counter(r['sequencing_technology'] for r in summary)),
  'ichorcna_rescued':[r['library_id'] for r in summary if r['profile_source']=='ichorcna_500kb'],
  'final_assessable':sum(r['final_cna_assessment']=='assessable' for r in summary),
  'primary_assessable':sum(r['primary_cna_assessment']=='assessable' for r in summary),'script':stamp(Path(__file__)),
  'inputs':[stamp(DATA/f) for f in ['figure_row_metadata.tsv','cna_summary.tsv','genome_profiles.npz','accepted_cna_events.tsv','ont_broad_profiles.npz','ont_broad_summary.tsv']]+fallback_inputs,
  'outputs':[stamp(DATA/f) for f in ['selected_cna_summary.tsv','selected_cna_profiles.npz','selected_cna_events.tsv']]})
 print('Selected CNA sources:',dict(collections.Counter(r['sequencing_technology'] for r in summary)),'; primary assessable:',sum(r['primary_cna_assessment']=='assessable' for r in summary),'/',len(summary),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',choices=['current','benchmark'],default='current');p.add_argument('--native-rescue',type=Path);a=p.parse_args();prepare(a.source,a.native_rescue)
