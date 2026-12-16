"""Train six methylation reference profiles from all published PBMC reference cells.

Uses the full per-cell percent-methylation matrix, not the 50-cell vignette or
the external sorted-cell signature used by the original authors for annotation.
Cell holdouts are within one donor and conditional on published candidate DMRs.
"""
import collections,warnings
import numpy as np
import pandas as pd
from scipy.optimize import nnls
from single_cell_reference_utils import *
def main():
 raw=BASE/'inputs/amethyst_single_cell_regions.tsv.gz';meta=read_tsv(BASE/'inputs/amethyst_cells.tsv');frame=pd.read_csv(raw,sep='\t',index_col=0)
 records=[dict(r,cell_type=r['type'],donor='D340161') for r in meta]
 if len({r['barcode'] for r in records})!=len(records):raise ValueError('Duplicate reference barcode')
 if not set(r['barcode'] for r in records)<=set(frame.columns):raise ValueError('Full published annotation/methylation pairing failed')
 X=frame[[r['barcode'] for r in records]].to_numpy(dtype=float)/100
 if not (((X>=0)&(X<=1))|np.isnan(X)).all():raise ValueError('Input is not percent methylation')
 train,test,mode=split_cells(records);cells=sorted({r['cell_type'] for r in records});labels=np.array([r['cell_type'] for r in records]);A=[];observed=[]
 for cell in cells:
  selected=train[labels[train]==cell];a=X[:,selected];n=np.isfinite(a).sum(axis=1)
  beta=np.divide(np.nansum(a,axis=1),n,out=np.full(len(a),np.nan),where=n>=10)
  A.append(beta);observed.append(n)
 A=np.stack(A,axis=1);observed=np.stack(observed,axis=1);coords=coordinates();lookup=collections.defaultdict(list)
 for i,(chrom,pos) in enumerate(coords):lookup[chrom].append((pos,i))
 regions=[];compatible=np.ones(len(frame),dtype=bool)
 for j,name in enumerate(frame.index):
  chrom,start,end=name.rsplit('_',2);start,end=int(start),int(end)
  # Whole dyads strictly inside the published interval avoid boundary convention ambiguity.
  hits=[(p,i) for p,i in lookup[chrom] if start<p and p+1<end]
  if not hits:compatible[j]=False;regions.append(None);continue
  regions.append(dict(marker_id=name,chrom=chrom,start=hits[0][0],end=hits[0][0]+2,region_start=start,region_end=end))
 A[~compatible]=np.nan
 ix,qc=select_markers(A);out=BASE/'inputs/atlases/sc_amethyst_pbmc6.tsv'
 # Overlapping reference regions would double count some native CpG calls.
 selected=[];last={}
 for i in sorted(ix,key=lambda i:(regions[i]['chrom'],regions[i]['region_start'])):
  r=regions[i]
  if r['region_start']<last.get(r['chrom'],-1):continue
  selected.append(int(i));last[r['chrom']]=r['region_end']
 ix=np.array(selected);qc.update(selected_regions=len(ix),overlapping_regions_removed=int(len(set(select_markers(A)[0]))-len(ix)),reference_observation_unit='one published cell-region percentage',minimum_observed_training_cells_per_type_region=10)
 write_tsv(out,[dict(regions[i],**dict(zip(cells,map(float,A[i])))) for i in ix])
 split=[dict(barcode=r['barcode'],cell_type=r['cell_type'],donor=r['donor'],split='train' if i in set(train) else 'holdout') for i,r in enumerate(records)]
 write_tsv(BASE/'source_data/amethyst_reference_cell_split.tsv',split)
 held=[]
 for i in test:
  y=X[ix,i];good=np.isfinite(y);pred='';reason='insufficient_observed_regions'
  if good.sum()>=50:
   v=nnls(A[ix][good],y[good])[0];pred=cells[int(np.argmax(v))];reason=''
  held.append(dict(barcode=records[i]['barcode'],true_published_label=labels[i],predicted_label=pred,observed_regions=int(good.sum()),evaluated=bool(pred),correct=bool(pred==labels[i]),reason=reason))
 write_tsv(BASE/'source_data/amethyst_heldout_cells.tsv',held)
 recalls={c:float(np.mean([r['correct'] for r in held if r['true_published_label']==c and r['evaluated']])) if any(r['true_published_label']==c and r['evaluated'] for r in held) else None for c in cells}
 panel=dict(id='sc_amethyst_pbmc6',domain='blood',source_family='acharya2024_amethyst2025',cells=cells,markers=len(ix),path=str(out),definition='cell_mean_region_methylation_fraction',hierarchy='flat',reference_level='published_individual_cell_region_matrix',reference_cells=len(records),training_cells=len(train),holdout_cells=len(test),prepared=stamp(out),source=[stamp(raw),stamp(BASE/'inputs/amethyst_cells.tsv')],reference_QC=qc,limitations='One donor; cell-split validation conditional on published candidate regions and author-assigned labels; not donor or patient validation. PBMC lacks granulocytes, erythroid cells and marrow progenitors.')
 write_json(BASE/'inputs/amethyst_atlas_manifest.json',[panel])
 write_json(BASE/'provenance/amethyst_training.json',dict(completed_at=now(),script=stamp(__file__),export_code=stamp(ROOT/'scripts/export_amethyst_metadata.R'),selection_code=stamp(ROOT/'scripts/single_cell_reference_utils.py'),policy=stamp(BASE/'inputs/training_policy.json'),inputs=panel['source'],raw_GEO_receipt=stamp(BASE/'provenance/geo_files/amethyst_pbmc_object.json'),output=stamp(out),split=stamp(BASE/'source_data/amethyst_reference_cell_split.tsv'),holdout_results=stamp(BASE/'source_data/amethyst_heldout_cells.tsv'),validation_mode=mode,trained_reference_cells=len(train),heldout_reference_cells=len(test),evaluated_holdout_cells=sum(r['evaluated'] for r in held),per_type_recall=recalls,balanced_accuracy=float(np.mean([v for v in recalls.values() if v is not None])),patient_label_training=False,donor_generalization_validated=False,region_definition='CpG dyads strictly inside published DMRs; no region beta replicated as per-CpG reference values'))
 print('Trained Amethyst:',len(train),'cells;',len(test),'held out;',len(ix),'regions; within-donor balanced accuracy',np.mean([v for v in recalls.values() if v is not None]),flush=True)
if __name__=='__main__':main()
