#!/usr/bin/env python3
"""Build coded, auditable Figure 1 source data from completed CNA stages."""
from pathlib import Path
import argparse,collections,csv,datetime as dt,gzip,hashlib,json,math,os,sys,uuid
import numpy as np
PAPER=Path(os.environ.get('PAPER_ROOT',Path(__file__).resolve().parents[3]))
DATA=PAPER/'Fig1/source_data'; PROV=PAPER/'Fig1/provenance'
PROJECTS={'FFPE':'Illumina_FFPE','Illumina_fresh':'Illumina_Fresh','ONT':'ONT_Fresh'}
ORDER={'FFPE':0,'Illumina_fresh':1,'ONT':2}
HG38=[248956422,242193529,198295559,190214555,181538259,170805979,159345973,145138636,138394717,133797422,135086622,133275309,114364328,107043718,101991189,90338345,83257441,80373285,58617616,64444167,46709983,50818468]

def read_table(path,delimiter='\t'):
 with Path(path).open(encoding='utf-8-sig',newline='') as h:return list(csv.DictReader(h,delimiter=delimiter))
def table(path,rows,fields=None):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('w',newline='') as h:
  w=csv.DictWriter(h,fieldnames=fields or list(rows[0]),delimiter='\t',extrasaction='raise');w.writeheader();w.writerows(rows)
def write_json(path,data):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 tmp=path.with_suffix(path.suffix+'.tmp-'+uuid.uuid4().hex);tmp.write_text(json.dumps(data,indent=2)+'\n');tmp.replace(path)
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def stamp(path):
 p=Path(path);s=p.stat();return {'path':str(p),'bytes':s.st_size,'mtime_ns':s.st_mtime_ns,'sha256':sha(p)}
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'run_settings/ont_nov2026_pool'))
import paper_cohort

def root_for(source,collection,sample=None):
 if collection=='ONT' and sample in paper_cohort.registered(PAPER):
  return PAPER/'oncotracer_outputs'/paper_cohort.PROJECT/'results'
 base=PAPER/'oncotracer_outputs' if source=='current' else Path(os.environ['BENCHMARK_ROOT'])
 if source=='current' and collection=='ONT' and sample is None and paper_cohort.completed(PAPER):
  return paper_cohort.coverage_view(PAPER)
 return base/PROJECTS[collection]/'results'
def inventory():
 sys.path.insert(0,str(PAPER/'Supp1'));import fusion_analysis as fa
 staged=paper_cohort.registered(PAPER);ready=paper_cohort.completed(PAPER)
 return [r for r in fa.discover(PAPER,None,False) if r['collection']!='ONT' or r['sample'] not in staged or r['sample'] in ready]

# Explicit translations of the current registry. Original text remains in the private source.
DX={
'LLA-B_COMUN_SNC1':'B-cell acute lymphoblastic leukemia; CNS1',
'LEUCEMIA_MIELOBLASTICA_ AGUDA_M5':'Acute myeloid leukemia, M5',
'LEUCEMIA_LINFOBLASTICA _AGUDA':'Acute lymphoblastic leukemia',
'LEUCEMIA _LINFOBLASTICA _AGUDA':'Acute lymphoblastic leukemia',
'LEUCEMIA_LINFOBASTICA _AGUDA _T21':'Acute lymphoblastic leukemia; trisomy 21 noted',
'LEUCEMIA_LINFOBLASTICA _PH (+)':'Philadelphia-positive acute lymphoblastic leukemia',
'ASTROCITOMA _PILOCITICO':'Pilocytic astrocytoma',
'CONTROL_NEGATIVO':'Non-oncological control','CONTROL_NO_ONCOLOGICO':'Non-oncological control',
'TUMOR MEDULAR':'Spinal cord tumor, unspecified',
'TUMOR_BULBOMEDULAR':'CNS tumor, bulbomedullary region',
'TUMOR_MESENCEFÁLICO':'CNS tumor, midbrain',
'TUMOR_CEREBRAL':'Brain tumor, histology unspecified',
'NF2_SCHWANNOMA_EPENDIMOMA':'NF2; schwannoma / ependymoma recorded',
'NEOPLASIA_LEPTOMENINGEA_CRANEO-ESPINAL_DISEMINADA':'Disseminated craniospinal leptomeningeal neoplasm',
'TUMOR_INTRAMEDULAR_CERVICAL_C6':'Intramedullary cervical tumor at C6',
'TUMOR_PINEAL':'Pineal tumor',
'LEUCEMIA_MIELOIDE_AGUDA_SECUNDARIA':'Secondary acute myeloid leukemia',
'LEUCEMIA_MIELOIDE_AGUDA':'Acute myeloid leukemia',
'LEUCEMIA_LINFOBLASTICA_AGUDA':'Acute lymphoblastic leukemia'}

def pathology_family(category):
 s=category.lower()
 if 'diffuse large b-cell' in s or 'high-grade' in s and 'b-cell' in s or 'mediastinal large b-cell' in s:return 'Large B-cell lymphoma'
 if 'follicular' in s:return 'Follicular / small B-cell lymphoma'
 if 'mantle cell' in s:return 'Mantle cell lymphoma'
 if 'small lymphocytic' in s or 'chronic lymphocytic' in s:return 'CLL / SLL'
 if 'hodgkin' in s and 'non-hodgkin' not in s:return 'Hodgkin lymphoma'
 if 'meningioma' in s:return 'Meningioma'
 if 'glioma' in s or 'glioblastoma' in s:return 'Glioma'
 if 'cyst' in s:return 'Benign cyst'
 return 'Unresolved pathology'

SPECIMEN_COMPARTMENTS={
 'SANGRE_PERIFERICA':'Peripheral blood','SANGRE_PERIFERICA_Y_MEDULA_OSEA':'Peripheral blood / bone marrow',
 'MEDULA_OSEA':'Bone marrow','CELL_FREE_DNA':'cfDNA','CEREBRO':'CNS tissue','TUMOR_INTRARRAQUIDEO':'CNS tissue',
 'TUMOR_SOLIDO_ESPINAL':'CNS tissue','TUMOR_MEDULAR':'CNS tissue','TUMOR_PINEAL':'CNS tissue'}
def specimen_compartment(record,collection,sample):
 if collection=='FFPE':return 'FFPE tissue'
 confirmed=record.get('specimen_compartment','').strip()
 if confirmed:return confirmed
 if sample=='LocalStudyef8ab1113aadc9c4':return 'cfDNA'
 raw=record.get('tipo_muestra','').strip().upper()
 return SPECIMEN_COMPARTMENTS.get(raw,'Unrecorded')

def metadata(source):
 records=read_table(PAPER/'metadata/patient_metadata.csv',',');aliases={};ffpe={}
 for r in records:
  for alias in json.loads(r.get('source_specimen_ids_json') or '[]'):
   if alias in aliases:raise ValueError('Ambiguous exact specimen alias: '+alias)
   aliases[alias]=r
  for obs in json.loads(r.get('ffpe_observations_json') or '[]'):
   m=obs.get('metadata',{});sid=m.get('sample')
   if not sid:continue
   if sid in ffpe and ffpe[sid]!=m:raise ValueError('Conflicting pathology: '+sid)
   ffpe[sid]=m
 rows=[]
 discovered=inventory();available_ids={item['library_id'] for item in discovered}
 for item in discovered:
  key=item['library_id'];r=aliases.get(key,{});col=item['collection'];sid=item['sample'];m=ffpe.get(sid,{}) if col=='FFPE' else {}
  original=r.get('clinical_diagnosis_current','').strip()
  dx=m.get('diagnosis_category_1','') if col=='FFPE' else DX.get(original,'Clinical diagnosis unavailable' if not original else 'Diagnosis requires translation review')
  src=m.get('database_source','') if col=='FFPE' else r.get('clinical_diagnosis_source','')
  if col=='FFPE' and not m:raise ValueError('Missing pathology for FFPE library '+sid)
  uncertain=any(x in (dx+' '+m.get('final_diagnosis','')).lower() for x in ['probable','compatible','favor','not established','suggestive','suspicious'])
  rows.append({'library_id':key,'collection':col,'sample':sid,'specimen_id':r.get('canonical_specimen_id',''),
    'analysis_role':item['role'],'specimen_type':m.get('specimen_organ','FFPE tissue') if col=='FFPE' else ('cfDNA' if sid=='LocalStudyef8ab1113aadc9c4' else 'ONT material' if col=='ONT' else 'Fresh blood'),
    'specimen_compartment':specimen_compartment(r,col,sid),
    'clinical_diagnosis':dx,'pathology_family':pathology_family(dx) if col=='FFPE' else 'Not an FFPE pathology group',
    'diagnosis_source':'FFPE pathology database' if col=='FFPE' else src or 'Not linked',
    'pathology_report_available':m.get('pathology_report_available','not applicable'),
    'diagnostic_qualifier':'Uncertainty present in pathology report' if uncertain else 'As recorded',
    'identity_status':'exact_registry_alias' if r else 'unlinked_library','source_mode':source,
    'linked_illumina_libraries':';'.join(a for a in json.loads(r.get('source_specimen_ids_json') or '[]') if a in available_ids and a.partition(':')[0] in ('FFPE','Illumina_fresh')),
    'methylome_input_technology':'ONT' if col=='ONT' else 'Not applicable: no methylation calls',
    'sequencing_simultaneity':'Not established from recorded library links'})
 rows.sort(key=lambda x:(ORDER[x['collection']],x['pathology_family'] if x['collection']=='FFPE' else x['analysis_role']=='control',x['sample']))
 total_sequenced=59+len(paper_cohort.completed(PAPER))
 if len(rows)!=total_sequenced or len({r['library_id'] for r in rows})!=total_sequenced:raise ValueError('Incomplete or duplicated sequencing inventory')
 exclusions=read_table(PAPER/'scripts/figure1_exclusions.tsv');excluded={r['library_id'] for r in exclusions}
 if not excluded<={r['library_id'] for r in rows}:raise ValueError('Unknown excluded library')
 table(DATA/'excluded_libraries.tsv',exclusions)
 scope=json.loads((PAPER/'scripts/figure1_scope.json').read_text());collections_in_scope=set(scope['collections'])
 outside=[{'library_id':r['library_id'],'collection':r['collection'],'reason':'Collection outside the configured study scope'} for r in rows if r['collection'] not in collections_in_scope]
 table(DATA/'out_of_scope_libraries.tsv',outside,fields=['library_id','collection','reason'])
 rows=[r for r in rows if r['library_id'] not in excluded and r['collection'] in collections_in_scope]
 table(DATA/'library_metadata.tsv',rows)
 table(DATA/'sequencing_technology_links.tsv',[{k:r[k] for k in ['library_id','sample','linked_illumina_libraries','methylome_input_technology','sequencing_simultaneity']} for r in rows])
 write_json(PROV/'metadata.json',{'created_utc':dt.datetime.now(dt.timezone.utc).isoformat(),'source':stamp(PAPER/'metadata/patient_metadata.csv'),'library_count':len(rows),'sequenced_library_count':total_sequenced,'figure_collections':scope['collections'],'out_of_scope_count':len(outside),'exclusions':exclusions,'join':'Exact collection:sample aliases; FFPE pathology observations by exact library code. No fuzzy joins.','privacy':'Whitelist of coded specimen IDs and pathology fields; names, IDs, dates of birth and contact details excluded.','source_mode':source})
 print('Prepared',len(rows),'study libraries;',sum(r['collection']=='ONT' and bool(r['linked_illumina_libraries']) for r in rows),'with exact Illumina links;',len(excluded),'explicit exclusion. Methylome inputs: ONT only.')

def weighted_median(values,weights):
 order=np.argsort(values,kind='stable');v=np.asarray(values)[order];w=np.asarray(weights)[order]
 return float(v[np.searchsorted(np.cumsum(w),sum(w)/2,side='left')])
def profile_from_bed(path,windows,offsets):
 values=collections.defaultdict(list);weights=collections.defaultdict(list)
 with Path(path).open() as h:
  for line in h:
   if line.startswith(('track','browser','#')) or not line.strip():continue
   f=line.rstrip().split('\t');c=f[0].removeprefix('chr')
   if c not in offsets:continue
   lo,hi=int(f[1]),int(f[2]);v=float(f[4])
   if not math.isfinite(v) or hi<=lo:continue
   for j in range(lo//1000000,(hi-1)//1000000+1):
    idx=offsets[c]+j
    if idx>=len(windows) or windows[idx]['chrom']!=c:raise ValueError('Out-of-bounds hg38 interval')
    win=windows[idx];w=max(0,min(hi,win['end_0based'])-max(lo,win['start_0based']))
    if w:values[idx].append(v);weights[idx].append(w)
 out=np.full(len(windows),np.nan)
 for idx,v in values.items():
  length=windows[idx]['end_0based']-windows[idx]['start_0based'];covered=sum(weights[idx])
  if covered>length:raise ValueError('Overlapping input bins would bias display aggregation')
  if covered/length>=.5:out[idx]=weighted_median(v,weights[idx])
 return out

def union_bp(events):
 total=0
 for c in map(str,range(1,23)):
  intervals=sorted((int(e['start'])-1,int(e['end'])) for e in events if e['chrom'].removeprefix('chr')==c)
  lo=hi=None
  for a,b in intervals:
   if lo is None:lo,hi=a,b
   elif a<=hi:hi=max(hi,b)
   else:total+=hi-lo;lo,hi=a,b
  if lo is not None:total+=hi-lo
 return total

def profiles(source):
 meta=read_table(DATA/'library_metadata.tsv')
 if {r['source_mode'] for r in meta}!={source}:raise ValueError('Run step 04 with the same source selection first')
 windows=[];offsets={}
 for c,length in enumerate(HG38,1):
  offsets[str(c)]=len(windows)
  for start in range(0,length,1000000):windows.append({'window':len(windows),'chrom':str(c),'start_0based':start,'end_0based':min(start+1000000,length)})
 matrix=np.full((len(meta),len(windows)),np.nan,dtype=np.float32);summaries=[];all_events=[];inputs=[];loaded={}
 for root in sorted({root_for(source,r['collection'],r['sample']) for r in meta}):
  ap=root/'06_workflow_summary/cna_assessment.tsv';ep=root/'03_cna_codification/cna_events.tsv';bp=root/'03_cna_codification/input_cna_files.tsv'
  loaded[root]=({r['sample']:r for r in read_table(ap)},read_table(ep),{r['sample']:r['input_file'] for r in read_table(bp)})
  inputs.extend(stamp(f) for f in [ap,ep,bp])
 for i,m in enumerate(meta):
  assess,ev,beds=loaded[root_for(source,m['collection'],m['sample'])];a=assess.get(m['sample'],{'assessment':'not_assessable','reason':'Missing assessment'})
  valid=a['assessment']=='assessable';events=[e for e in ev if e['sample']==m['sample'] and e['chrom'].removeprefix('chr') in offsets]
  if not valid and events:raise ValueError('Unassessable sample has retained CNA events: '+m['library_id'])
  if valid:
   path=Path(beds[m['sample']]);inputs.append(stamp(path));matrix[i]=profile_from_bed(path,windows,offsets)
  summ=dict(m,assessment=a['assessment'],assessment_reason=a.get('reason',''),median_reads_per_bin=a.get('median_reads_per_bin',''),
    cna_profile=a.get('cna_profile','standard'),accepted_events=len(events) if valid else '',altered_mb=round(union_bp(events)/1e6,5) if valid else '',
    genome_fraction_altered=union_bp(events)/sum(HG38) if valid else '',display_windows=int(np.isfinite(matrix[i]).sum()))
  summaries.append(summ)
  all_events.extend(dict(library_id=m['library_id'],collection=m['collection'],sample=e['sample'],state=e['state'],chrom=e['chrom'],start_1based=e['start'],end_1based=e['end'],mean_log2=e['mean_log2'],size_mb=e['size_mb']) for e in events)
 table(DATA/'genome_windows.tsv',windows);table(DATA/'cna_summary.tsv',summaries)
 table(DATA/'accepted_cna_events.tsv',all_events,fields=['library_id','collection','sample','state','chrom','start_1based','end_1based','mean_log2','size_mb'])
 np.savez_compressed(DATA/'genome_profiles.npz',log2=matrix,library_id=np.array([r['library_id'] for r in meta]))
 with gzip.open(DATA/'genome_profiles.tsv.gz','wt',newline='') as h:
  w=csv.writer(h,delimiter='\t');w.writerow(['library_id']+[f"chr{x['chrom']}:{x['start_0based']+1}-{x['end_0based']}" for x in windows])
  for row,m in zip(matrix,meta):w.writerow([m['library_id']]+['NA' if not np.isfinite(v) else f'{v:.6g}' for v in row])
 write_json(PROV/'profiles.json',{'created_utc':dt.datetime.now(dt.timezone.utc).isoformat(),'source_mode':source,'status':'PREVIEW: current resumed runs' if source=='current' else 'Benchmark data; final validation required','inputs':inputs,'display':'Autosomal hg38, 1 Mb windows; overlap-weighted median of refined bins; at least 50% of each window covered by finite source bins; missing and unassessable shown grey.','events':'Retained current pipeline events, not display thresholds; overlapping event spans unioned for burden. 1-based inclusive event coordinates converted to half-open for union.','window_count':len(windows),'assessable_libraries':sum(r['assessment']=='assessable' for r in summaries)})
 export_ont_broad(source,meta,windows,offsets)
 print('Prepared profiles:',len(meta),'libraries;',sum(r['assessment']=='assessable' for r in summaries),'assessable;',len(all_events),'retained autosomal events.')

def export_ont_broad(source,meta,windows,offsets):
 selected={r['sample'] for r in meta if r['collection']=='ONT'}
 screen_paths=sorted({root_for(source,'ONT',s)/'06_workflow_summary/experimental_broad_cna/screen.json' for s in selected})
 reports=[json.loads(p.read_text()) for p in screen_paths]
 data=reports[0]
 rows=[];regions=[];matrix=[];ids=[]
 for sample in (s for item in reports for s in item['samples']):
  if sample['sample'] not in selected:continue
  available=sample['status']=='experimental_screen_available'
  vals=collections.defaultdict(list);weights=collections.defaultdict(list)
  for r in sample['regions']:
   regions.append({'library_id':'ONT:'+sample['sample'],'sample':sample['sample'],'role':sample['sample_role'],**{k:r.get(k,'') for k in ['region','status','start','end','observed_reads','expected_reads','log2_ratio','lower_bound','upper_bound','interval_percent','approximate_q','reason']}})
   if not available or r['status']=='not_assessable' or 'log2_ratio' not in r:continue
   c=r['region'].rstrip('pq');lo=int(r['start'])-1;hi=int(r['end'])
   for j in range(lo//1000000,(hi-1)//1000000+1):
    idx=offsets[c]+j;w=windows[idx];overlap=max(0,min(hi,w['end_0based'])-max(lo,w['start_0based']))
    if overlap:vals[idx].append(float(r['log2_ratio']));weights[idx].append(overlap)
  profile=np.full(len(windows),np.nan,dtype=np.float32)
  for idx,v in vals.items():
   if sum(weights[idx])/(windows[idx]['end_0based']-windows[idx]['start_0based'])>=.5:profile[idx]=np.average(v,weights=weights[idx])
  matrix.append(profile);ids.append('ONT:'+sample['sample'])
  rows.append({'library_id':ids[-1],'sample':sample['sample'],'role':sample['sample_role'],'status':sample['status'],'reason':sample['reason'],'usable_reads':sample['total_usable_reads'],'tested_regions':sum(r['status']!='not_assessable' for r in sample['regions']) if available else 0,'candidate_regions':sum(r['status'].startswith('candidate_broad_') for r in sample['regions']) if available else '', 'interpretation':'Exploratory chromosome/arm screen; primary CNA eligibility unchanged'})
 table(DATA/'ont_broad_summary.tsv',rows);table(DATA/'ont_broad_regions.tsv',regions)
 np.savez_compressed(DATA/'ont_broad_profiles.npz',log2=np.asarray(matrix),library_id=np.array(ids))
 write_json(PROV/'ont_broad.json',{'source':stamp(screen_paths[0]),'sources':[stamp(p) for p in screen_paths],'notice':data['notice'],'policy':data['policy'],'included_libraries':len(rows),'available_libraries':sum(r['status']=='experimental_screen_available' for r in rows),'display':'Region-level ratios are extended over their chromosome/arm span for display, not focal measurements. No additional CNA calling or eligibility changes.'})
 print('ONT broad screen:',sum(r['status']=='experimental_screen_available' for r in rows),'of',len(rows),'available; all',sum(r['role']=='normal' for r in rows),'included controls retained.')


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('step',choices=['metadata','profiles']);p.add_argument('--source',choices=['current','benchmark'],default='current');a=p.parse_args()
 globals()[a.step](a.source)
if __name__=='__main__':main()
