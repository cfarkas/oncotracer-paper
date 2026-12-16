"""Reference-only feature selection and cell/donor separation for Figure 4."""
import collections
import numpy as np
from benchmark_common import ROOT,read_tsv,load_json,write_json,write_tsv,stamp,sha,now
BASE=ROOT/'single_cell'
POLICY=load_json(BASE/'inputs/training_policy.json')
def coordinates():
 return [(c,int(s)) for c,s,e in (line.split() for line in (BASE/'inputs/array_markers.bed').read_text().splitlines())]
def split_cells(records):
 """Hold out a donor only if every class can be represented on both sides."""
 rng=np.random.default_rng(POLICY['seed']);types=sorted({r['cell_type'] for r in records})
 common=set.intersection(*[{r['donor'] for r in records if r['cell_type']==c} for c in types])
 if len(common)>=2:
  donor=sorted(common)[-1];test=[i for i,r in enumerate(records) if r['donor']==donor]
  return np.array([i for i in range(len(records)) if i not in set(test)]),np.array(test),'held_out_donor:'+donor
 train=[];test=[]
 for c in types:
  ix=np.array([i for i,r in enumerate(records) if r['cell_type']==c]);rng.shuffle(ix)
  if len(ix)<2:raise ValueError('Cannot hold out a reference cell for '+c)
  n=max(1,round(POLICY['reference_cell_holdout_fraction']*len(ix)));test.extend(ix[:n]);train.extend(ix[n:])
 return np.array(sorted(train)),np.array(sorted(test)),'within_donor_cell_holdout;not_donor_generalization'
def select_markers(A,coverage=None):
 """Choose only from finite training-reference profiles, without patient data."""
 A=np.asarray(A);valid=np.isfinite(A).all(axis=1)&((A>=0)&(A<=1)).all(axis=1)
 if coverage is not None:valid&=(coverage>=POLICY['minimum_total_reference_calls_per_type']).all(axis=1)
 selected=set();pair_counts=[]
 for i in range(A.shape[1]):
  for j in range(i+1,A.shape[1]):
   ix=np.flatnonzero(valid&(np.abs(A[:,i]-A[:,j])>=POLICY['minimum_beta_contrast']))
   order=ix[np.argsort(-np.abs(A[ix,i]-A[ix,j]),kind='stable')]
   pair_counts.append(int(len(ix)));selected.update(order[:POLICY['marker_selection_max_per_pair']])
 ix=np.array(sorted(selected),dtype=int)
 if len(ix)>POLICY['maximum_markers_per_atlas']:
  # Deterministic, pair-balanced round robin; no post-fit feature tuning.
  chosen=set();lists=[]
  for i in range(A.shape[1]):
   for j in range(i+1,A.shape[1]):
    d=np.abs(A[:,i]-A[:,j]);z=np.flatnonzero(valid&(d>=POLICY['minimum_beta_contrast']))
    lists.append(z[np.argsort(-d[z],kind='stable')][:POLICY['marker_selection_max_per_pair']])
  for k in range(POLICY['marker_selection_max_per_pair']):
   for ls in lists:
    if k<len(ls):chosen.add(int(ls[k]))
    if len(chosen)>=POLICY['maximum_markers_per_atlas']:break
   if len(chosen)>=POLICY['maximum_markers_per_atlas']:break
  ix=np.array(sorted(chosen),dtype=int)
 if len(ix)<50:raise ValueError('Fewer than 50 compatible reference markers')
 return ix,dict(complete_candidate_markers=int(valid.sum()),selected_markers=len(ix),minimum_candidate_pair_contrasts=min(pair_counts),selection='training-reference-only; pair-balanced absolute CpG contrasts; no patient labels or coverage')
def save_panel(aid,domain,family,cells,A,source_stamps,coverage=None,extra=None):
 ix,qc=select_markers(A,coverage);coords=coordinates();path=BASE/'inputs/atlases'/(aid+'.tsv')
 rows=[dict(marker_id=f'{coords[i][0]}:{coords[i][1]}',chrom=coords[i][0],start=coords[i][1],end=coords[i][1]+2,**dict(zip(cells,map(float,A[i])))) for i in ix]
 write_tsv(path,rows)
 return dict(id=aid,domain=domain,source_family=family,cells=cells,markers=len(ix),path=str(path),definition='methylated_fraction',hierarchy='flat',prepared=stamp(path),source=source_stamps,reference_QC=qc,**(extra or {})),ix
