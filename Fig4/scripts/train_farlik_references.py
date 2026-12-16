"""Train an adult hematopoietic panel with true single cells and sorted backgrounds."""
import collections
import numpy as np
from single_cell_reference_utils import *
def main():
 catalog=[r for r in load_json(BASE/'inputs/geo_resource_catalog.json')['resources'] if r['resource']=='farlik2016'];records=[];sources=[];mat=[];tot=[]
 for r in catalog:
  path=BASE/'cache/farlik_candidates'/(r['id']+'.npz');rec=path.with_suffix('.json')
  if not path.exists() or not rec.exists():raise ValueError('Incomplete Farlik reference collection: '+r['id'])
  if r['cell_type']=='HSCfl':continue # fetal liver is contextual, not an adult blood reference
  receipt=load_json(rec)
  if sha(path)!=receipt['output']['sha256']:raise ValueError('Changed reference counts')
  z=np.load(path);mat.append(z['methylated']);tot.append(z['total']);sources.append(stamp(rec))
  # D identifiers are local experimental labels, not established cross-type donor IDs.
  records.append(dict(r,cell_type={'HSCbm':'HSC','MPPbm':'MPP'}.get(r['cell_type'],r['cell_type']),donor='unresolved_cross_type_donor_identity'))
 M=np.stack(mat,axis=1);N=np.stack(tot,axis=1);coords=coordinates();bychrom={c:np.array([(p,i) for i,(ch,p) in enumerate(coords) if ch==c],dtype=np.int64) for c in {c for c,p in coords}}
 # Fixed published immune DMRs retain sparse single-cell observations without
 # inventing per-CpG values from regional means.
 region_M=[];region_N=[];regions=[];last={}
 for r in read_tsv(BASE/'inputs/amethyst_published_regions.tsv'):
  chrom=r['chrom']
  if chrom not in bychrom:continue
  start,end=int(r['start']),int(r['end']);points=bychrom[chrom]
  lo=np.searchsorted(points[:,0],start,side='right');hi=np.searchsorted(points[:,0],end-1,side='left')
  if lo==hi or start<last.get(chrom,-1):continue
  target=points[lo:hi,1];regions.append(dict(marker_id=f'{chrom}_{start}_{end}',chrom=chrom,start=int(points[lo,0]),end=int(points[lo,0])+2,region_start=start,region_end=end))
  region_M.append(M[target].sum(axis=0));region_N.append(N[target].sum(axis=0));last[chrom]=end
 M=np.stack(region_M);N=np.stack(region_N);train,test,mode=split_cells(records);types=sorted({r['cell_type'] for r in records});labels=np.array([r['cell_type'] for r in records]);mt=[];nt=[]
 for c in types:
  target=train[labels[train]==c];mt.append(M[:,target].sum(axis=1));nt.append(N[:,target].sum(axis=1))
 mt=np.stack(mt,axis=1);nt=np.stack(nt,axis=1);A=np.divide(mt,nt,out=np.full(mt.shape,np.nan),where=nt>0)
 ix,qc=select_markers(A,nt);path=BASE/'inputs/atlases/sc_farlik_marrow.tsv'
 write_tsv(path,[dict(regions[i],**dict(zip(types,map(float,A[i])))) for i in ix])
 panel=dict(id='sc_farlik_marrow',domain='blood',source_family='farlik2016',cells=types,markers=len(ix),path=str(path),definition='pooled_region_methylation_fraction',hierarchy='flat',prepared=stamp(path),source=sources,reference_QC=qc,reference_level='single_cells_plus_sorted_1000_cell_backgrounds',single_cells=sum(r['cell_number']==1 for r in records),sorted_background_profiles=sum(r['cell_number']==1000 for r in records),training_profiles=len(train),holdout_profiles=len(test),limitations='Single cells and pooled backgrounds have separate provenance. Study-local donor IDs are not resolved across categories. Held-out reference profiles do not establish donor generalization. Fetal liver HSC excluded. Exact interior CpG counts are aggregated within published immune DMRs; no regional beta is replicated over CpGs.')
 # Evaluate held-out profiles against training references; M/N retain missingness.
 from benchmark_models import fit
 held=[]
 for j in test:
  n=N[ix,j];m=M[ix,j];good=n>0;pred='';reason='insufficient_reference_evidence'
  if good.sum()>=50 and n.sum()>=200:
   try:w=fit('NNLS',A[ix],m,n);pred=types[int(np.argmax(w))];reason=''
   except Exception as e:reason=str(e)
  held.append(dict(id=records[j]['id'],true_published_label=labels[j],cell_number=records[j]['cell_number'],predicted_label=pred,covered_markers=int(good.sum()),evaluated=bool(pred),correct=pred==labels[j],reason=reason))
 write_tsv(BASE/'source_data/farlik_heldout_profiles.tsv',held)
 write_tsv(BASE/'source_data/farlik_reference_split.tsv',[dict(id=r['id'],cell_type=r['cell_type'],cell_number=r['cell_number'],study_local_donor=catalog[[a['id'] for a in catalog].index(r['id'])]['donor'],split='train' if i in set(train) else 'holdout') for i,r in enumerate(records)])
 write_json(BASE/'inputs/farlik_atlas_manifest.json',[panel]);write_json(BASE/'provenance/farlik_training.json',dict(completed_at=now(),script=stamp(__file__),selection_code=stamp(ROOT/'scripts/single_cell_reference_utils.py'),policy=stamp(BASE/'inputs/training_policy.json'),validation_mode='reference_profile_holdout;donor_confounding_unresolved',single_cells=panel['single_cells'],sorted_background_profiles=panel['sorted_background_profiles'],output=stamp(panel['path']),split=stamp(BASE/'source_data/farlik_reference_split.tsv'),heldout=stamp(BASE/'source_data/farlik_heldout_profiles.tsv'),patient_label_training=False,donor_generalization_validated=False))
 print('Farlik panel trained:',len(types),'categories',len(ix),'regions',flush=True)
if __name__=='__main__':main()
