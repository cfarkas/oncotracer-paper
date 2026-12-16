#!/usr/bin/env python3
"""Unsupervised FFPE CNA map: exact state-aware interval overlap, independent pathology colors."""
import collections,datetime as dt,json
from pathlib import Path
import numpy as np
import sklearn
from sklearn.manifold import TSNE,trustworthiness
from threadpoolctl import threadpool_limits
from paper_data import DATA,PROV,HG38,read_table,table,write_json,stamp,sha

PRIMARY={'perplexity':5,'random_state':2026,'metric':'precomputed','init':'random','method':'exact','learning_rate':'auto','early_exaggeration':12,'max_iter':2000}

def merge_intervals(intervals):
 out=[]
 for lo,hi in sorted(intervals):
  if not 0<=lo<hi:raise ValueError('Invalid genomic interval')
  if out and lo<=out[-1][1]:out[-1]=(out[-1][0],max(out[-1][1],hi))
  else:out.append((lo,hi))
 return out

def encode_events(events):
 groups=collections.defaultdict(list)
 for e in events:
  c=e['chrom'].removeprefix('chr');state={'gain':'gain','amplification':'gain','loss':'loss','deep_loss':'loss'}.get(e['state'])
  if state not in ('gain','loss') or not c.isdigit() or not 1<=int(c)<=22:raise ValueError('Expected autosomal gain/loss event')
  lo=int(e['start'])-1;hi=min(int(e['end']),HG38[int(c)-1])
  if not 0<=lo<hi:raise ValueError('CNA event lies outside the reference')
  groups[(c,state)].append((lo,hi))
 return {k:merge_intervals(v) for k,v in groups.items()}

def intersection_bp(a,b):
 i=j=total=0
 while i<len(a) and j<len(b):
  lo=max(a[i][0],b[j][0]);hi=min(a[i][1],b[j][1]);total+=max(0,hi-lo)
  if a[i][1]<b[j][1]:i+=1
  else:j+=1
 return total

def burden(x):return sum(hi-lo for spans in x.values() for lo,hi in spans)
def jaccard_distance(a,b):
 shared=sum(intersection_bp(a.get(k,[]),b.get(k,[])) for k in a.keys()|b.keys());union=burden(a)+burden(b)-shared
 return 1-shared/union if union else 0.

def embed(distance,perplexity=5,seed=2026):
 # No clinical, model-prediction, cohort or pathology labels enter this function.
 d=np.array(distance,dtype=float,copy=True)
 if d.ndim!=2 or d.shape[0]!=d.shape[1] or not np.isfinite(d).all() or not np.allclose(d,d.T) or not np.allclose(np.diag(d),0):raise ValueError('Invalid distance matrix')
 if not 0<perplexity<len(d):raise ValueError('Perplexity must be smaller than the number of informative libraries')
 params=dict(PRIMARY,perplexity=perplexity,random_state=seed)
 with threadpool_limits(limits=1):
  model=TSNE(**params);coords=model.fit_transform(d)
 return coords,float(model.kl_divergence_)

def neighbors_from_distance(d,k=3):
 x=np.asarray(d).copy();np.fill_diagonal(x,np.inf)
 return [set(v) for v in np.argsort(x,axis=1,kind='stable')[:,:k]]
def geometry_distance(y):return np.sqrt(((y[:,None]-y[None,:])**2).sum(axis=2))

def main():
 source_rows=read_table(DATA/'selected_cna_summary.tsv');ffpe=[r for r in source_rows if r['collection']=='FFPE']
 events=read_table(DATA/'selected_cna_events.tsv');encoded={};included=[];excluded=[];intervals=[]
 for r in ffpe:
  key=r['library_id'];own=[e for e in events if e['library_id']==key]
  reason='Primary CNA not assessable' if r['primary_cna_assessment']!='assessable' else 'No accepted CNA calls' if not own else ''
  if reason:
   excluded.append({'library_id':key,'sample':r['sample'],'reason':reason,'accepted_events':r['accepted_events'],'pathology_family':r['pathology_family']});continue
  if len(own)!=int(r['accepted_events']):raise ValueError('FFPE call count disagrees with accepted events')
  encoded[key]=encode_events(own);included.append(r)
  for (chrom,state),spans in encoded[key].items():
   for lo,hi in spans:intervals.append({'library_id':key,'chrom':chrom,'state':state,'start_0based':lo,'end_0based':hi})
 ids=[r['library_id'] for r in included];d=np.array([[jaccard_distance(encoded[a],encoded[b]) for b in ids] for a in ids])
 if len(ids)<6:raise ValueError('Too few informative FFPE libraries for the configured exploratory map')
 coords,kl=embed(d);original_neighbors=neighbors_from_distance(d)
 primary_neighbors=neighbors_from_distance(geometry_distance(coords));sensitivity=[];runs=[]
 for perplexity in [3,5,8]:
  for seed in [2026,2027,2028]:
   y,loss=(coords,kl) if perplexity==5 and seed==2026 else embed(d,perplexity,seed)
   neigh=neighbors_from_distance(geometry_distance(y));tw=float(trustworthiness(d.copy(),y,n_neighbors=3,metric='precomputed'))
   overlap=float(np.mean([len(a&b)/3 for a,b in zip(original_neighbors,neigh)]))
   stable=float(np.mean([len(a&b)/len(a|b) for a,b in zip(primary_neighbors,neigh)]))
   runs.append({'perplexity':perplexity,'seed':seed,'KL_divergence':loss,'trustworthiness_3NN':tw,'CNA_neighbor_recall_3NN':overlap,'neighbor_Jaccard_to_primary':stable,'is_primary':perplexity==5 and seed==2026})
   sensitivity.extend({'library_id':key,'perplexity':perplexity,'seed':seed,'tSNE1':float(y[i,0]),'tSNE2':float(y[i,1])} for i,key in enumerate(ids))
 output=[{'library_id':r['library_id'],'sample':r['sample'],'tSNE1':float(coords[i,0]),'tSNE2':float(coords[i,1]),
  'pathology_family':r['pathology_family'],'clinical_diagnosis':r['clinical_diagnosis'],'diagnostic_qualifier':r['diagnostic_qualifier'],
  'accepted_events':r['accepted_events'],'altered_state_bp':burden(encoded[r['library_id']]),'source_mode':r['source_mode']} for i,r in enumerate(included)]
 table(DATA/'ffpe_cna_map.tsv',output)
 table(DATA/'ffpe_cna_map_unembedded.tsv',excluded,fields=['library_id','sample','reason','accepted_events','pathology_family'])
 table(DATA/'ffpe_cna_map_intervals.tsv',intervals)
 table(DATA/'ffpe_cna_map_sensitivity.tsv',sensitivity);table(DATA/'ffpe_cna_map_sensitivity_metrics.tsv',runs)
 table(DATA/'ffpe_pathology_labels.tsv',[{k:r[k] for k in ['library_id','sample','clinical_diagnosis','pathology_family','diagnostic_qualifier','diagnosis_source']} for r in ffpe])
 np.savez_compressed(DATA/'ffpe_cna_distance.npz',distance=d,library_id=np.asarray(ids))
 names=['ffpe_cna_map.tsv','ffpe_cna_map_unembedded.tsv','ffpe_cna_map_intervals.tsv','ffpe_cna_map_sensitivity.tsv','ffpe_cna_map_sensitivity_metrics.tsv','ffpe_pathology_labels.tsv','ffpe_cna_distance.npz']
 write_json(PROV/'ffpe_cna_map.json',{'created_utc':dt.datetime.now(dt.timezone.utc).isoformat(),'method':'t-SNE of precomputed state-aware genomic Jaccard distances',
  'state_mapping':{'gain':'gain','amplification':'gain','loss':'loss','deep_loss':'loss'},
  'distance_definition':'1 minus shared accepted gain/loss bases divided by their union, matched by chromosome and state; overlapping calls unioned within state; hg38 autosomes; 1-based inclusive coordinates converted to 0-based half-open.',
  'primary_parameters':PRIMARY,'selection_rule':'Primary perplexity and seed fixed before inspection; sensitivity runs are not chosen for disease separation.',
  'sklearn_version':sklearn.__version__,'labels_used_to_fit':False,'imputation':False,'PCA_used':False,'validated_classifier':False,
  'FFPE_libraries':len(ffpe),'embedded_libraries':len(ids),'unembedded_libraries':len(excluded),
  'clinical_labels':'Independent pathology added only after fitting; no tumor subtype is inferred by the map.',
  'limitations':'Small cohort; overlap and layout sensitivity are expected. A point is one sequencing library, not a cell or synthetic replicate. Zero accepted calls are not proof of a copy-neutral genome; these libraries are shown outside the embedding.',
  'primary_quality':next(r for r in runs if r['is_primary']),
  'sensitivity_neighbor_Jaccard_range':[min(r['neighbor_Jaccard_to_primary'] for r in runs if not r['is_primary']),max(r['neighbor_Jaccard_to_primary'] for r in runs if not r['is_primary'])],
  'script':stamp(Path(__file__)),'inputs':[stamp(DATA/f) for f in ['selected_cna_summary.tsv','selected_cna_events.tsv']],
  'outputs':[stamp(DATA/f) for f in names]})
 print('FFPE CNA map:',len(ids),'informative libraries;',len(excluded),'with no informative accepted calls shown separately;',next(r['trustworthiness_3NN'] for r in runs if r['is_primary']),'3-NN trustworthiness.',flush=True)
if __name__=='__main__':main()
