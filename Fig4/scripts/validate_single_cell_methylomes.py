"""Validate reference-cell separation, native evidence and the completed expansion."""
import collections,gzip
import numpy as np
import pandas as pd
from benchmark_common import *
BASE=ROOT/'single_cell'
def main():
 checks=[]
 def check(name,ok):
  checks.append(dict(check=name,passed=bool(ok)))
  if not ok:raise AssertionError(name)
 def current(s):
  check('Current '+s['path'],sha(s['path'])==s['sha256'])
 panels=load_json(BASE/'inputs/atlas_manifest.json');policy=load_json(BASE/'inputs/training_policy.json')
 check('Reference training excludes patient labels',policy['patient_labels_used'] is False)
 check('The ONT cohort is not claimed to be single-cell',policy['raw_patient_single_cells'] is False)
 for a in panels:
  current(a['prepared']);check(a['id']+' distinct category labels',len(set(a['cells']))==len(a['cells']))
  for source in a['source']:current(source)
  rows=read_tsv(a['path']);check(a['id']+' declared marker count',len(rows)==a['markers'])
  if 'region_start' in rows[0]:
   last={}
   for r in sorted(rows,key=lambda r:(r['chrom'],int(r['region_start']))):
    s,e=int(r['region_start']),int(r['region_end']);p=int(r['start'])
    check(a['id']+' strict interior CpG '+r['marker_id'],s<p and p+1<e and s>=last.get(r['chrom'],-1));last[r['chrom']]=e
 receipt=load_json(BASE/'provenance/ONT_extraction.json')
 for k in ['adapter','native_extractor','candidate_manifest']:current(receipt[k])
 samples=read_tsv(ROOT/'source_data/library_inventory.tsv');check('All 19 libraries extracted',len(receipt['receipts'])==len(samples)==19)
 for s in samples:
  r=load_json(BASE/'cache'/s['sample']/'array_extraction.json');current(r['output'])
  check(s['sample']+' unchanged original BAM',r['inputs']['bam']==stamp(s['bam'],False))
  check(s['sample']+' current new CpG candidates',r['inputs']['bed_sha256']==sha(BASE/'inputs/array_markers.bed'))
  z=np.load(r['output']['path']);flags=z['flags']
  for shift in [0,2,4]:check(s['sample']+' methylated counts bounded at '+str(shift),np.all(((flags>>(shift+1))&1)<=((flags>>shift)&1)))
 # Reconstruct training means from the published individual-cell values.
 ar=load_json(BASE/'provenance/amethyst_training.json')
 for key in ['script','export_code','selection_code','policy','output','split','holdout_results']:current(ar[key])
 for item in ar['inputs']:current(item)
 er=load_json(BASE/'provenance/amethyst_export.json')
 for item in list(er['inputs'].values())+er['outputs']:current(item)
 split=read_tsv(ar['split']['path']);train=[r for r in split if r['split']=='train'];test=[r for r in split if r['split']=='holdout'];all_ids=[r['barcode'] for r in split]
 check('3138 distinct reference cells',len(set(all_ids))==len(all_ids)==3138)
 check('No cell leakage across train and holdout',not(set(r['barcode'] for r in train)&set(r['barcode'] for r in test)))
 check('No donor-generalization or patient-training claim',not ar['donor_generalization_validated'] and not ar['patient_label_training'])
 frame=pd.read_csv(BASE/'inputs/amethyst_single_cell_regions.tsv.gz',sep='\t',index_col=0)
 a=next(a for a in panels if a['id']=='sc_amethyst_pbmc6');rows=read_tsv(a['path']);regions=[r['marker_id'] for r in rows]
 for cell in a['cells']:
  ids=[r['barcode'] for r in train if r['cell_type']==cell];values=frame.loc[regions,ids].to_numpy(dtype=float)/100
  reconstructed=np.nanmean(values,axis=1);actual=np.array([float(r[cell]) for r in rows])
  check(cell+' reference means reconstructed from training cells only',np.allclose(reconstructed,actual,rtol=0,atol=1e-12))
  check(cell+' at least 10 observed reference cells per retained region',np.all(np.isfinite(values).sum(axis=1)>=10))
 held=read_tsv(ar['holdout_results']['path']);check('Every held-out cell retained in results',set(r['barcode'] for r in held)==set(r['barcode'] for r in test))
 recalls=[]
 for cell in a['cells']:
  selected=[r for r in held if r['true_published_label']==cell and r['evaluated']=='True'];recalls.append(np.mean([r['predicted_label']==cell for r in selected]))
 check('Balanced accuracy is class-balanced and reproducible',abs(np.mean(recalls)-ar['balanced_accuracy'])<1e-12)
 # An independent raw-file check catches accidental one-base Farlik shifts.
 raw=next(p for p in (ROOT/'raw_data/single_cell_methylomes/farlik2016').glob('GSM2324443_*.txt.gz'));targets={(c,int(p)):i for i,(c,p,e) in enumerate(line.split() for line in (BASE/'inputs/array_markers.bed').read_text().splitlines())}
 m=np.zeros(len(targets),dtype=np.int64);n=m.copy()
 with gzip.open(raw,'rt') as f:
  for line in f:
   c,p,mm,nn=line.split();i=targets.get((c,int(p)-1))
   if i is not None:m[i]+=int(mm);n[i]+=int(nn)
 z=np.load(BASE/'cache/farlik_candidates/GSM2324443.npz')
 check('Raw single-cell count mapping independently verifies one-based C convention',np.array_equal(m,z['methylated']) and np.array_equal(n,z['total']))
 if any(a['id']=='sc_farlik_marrow' for a in panels):
  fr=load_json(BASE/'provenance/farlik_training.json')
  for key in ['script','selection_code','policy','output','split','heldout']:current(fr[key])
  check('183 true Farlik cells remain distinct from 56 adult pooled backgrounds',fr['single_cells']==183 and fr['sorted_background_profiles']==56)
 check('No retired assessment PDF anywhere under Figure 4',not list(ROOT.rglob('Figure_4_method_assessment.pdf')))
 check('Context-only SIMPLE/HSC sources do not earn invented full-panel votes',not any(a['source_family'] in ['simple2024','hui2018'] for a in panels))
 write_json(BASE/'provenance/validation.json',dict(status='passed',completed_at=now(),script=stamp(__file__),checks=len(checks),results=checks,reference_manifest=stamp(BASE/'inputs/atlas_manifest.json'),patient_label_training=False,biological_accuracy_validated=False))
 print('PASS:',len(checks),'single-cell science checks',flush=True)
if __name__=='__main__':main()
