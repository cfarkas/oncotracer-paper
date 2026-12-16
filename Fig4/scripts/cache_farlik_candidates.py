"""Extract reference-cell methylated/total counts at the fixed hg38 CpGs.

GSE87196 uses one-based cytosine coordinates. Single cells and pooled sorted
backgrounds retain their original identities and are never equated.
"""
import argparse,concurrent.futures
import numpy as np
import pandas as pd
from single_cell_reference_utils import *

def one(a):
 raw=ROOT/'raw_data/single_cell_methylomes'/a['path'];receipt=BASE/'provenance/geo_files'/(a['id']+'.json')
 dest=BASE/'cache/farlik_candidates'/(a['id']+'.npz');rec=dest.with_suffix('.json');dest.parent.mkdir(parents=True,exist_ok=True)
 first=load_json(receipt);inputs=dict(raw=stamp(raw),candidates=stamp(BASE/'inputs/array_markers.bed'),script=stamp(__file__))
 if inputs['raw']['sha256']!=first['sha256']:raise ValueError('Changed reference raw data')
 if dest.exists() and rec.exists():
  old=load_json(rec)
  if old['inputs']==inputs and sha(dest)==old['output']['sha256']:return
 coords=coordinates();bychrom={c:np.array([(p,i) for i,(ch,p) in enumerate(coords) if ch==c]) for c in ['chr'+str(i) for i in range(1,23)]}
 M=np.zeros(len(coords),dtype=np.int64);N=M.copy();total_rows=0;bad=0
 for frame in pd.read_csv(raw,sep='\t',header=None,names=['chrom','pos','m','n'],dtype={'chrom':str,'pos':'int64','m':'int64','n':'int64'},chunksize=500000):
  total_rows+=len(frame)
  if ((frame.m<0)|(frame.n<frame.m)).any():raise ValueError('Invalid methylated/total counts')
  for c,group in frame.groupby('chrom',sort=False):
   if c not in bychrom:continue
   positions=group.pos.to_numpy()-1;target=bychrom[c];idx=np.searchsorted(target[:,0],positions)
   good=(idx<len(target))&(target[np.minimum(idx,len(target)-1),0]==positions)
   out=target[idx[good],1];np.add.at(M,out,group.m.to_numpy()[good]);np.add.at(N,out,group.n.to_numpy()[good])
 np.savez_compressed(dest,methylated=M,total=N)
 write_json(rec,dict(completed_at=now(),inputs=inputs,output=stamp(dest),metadata=a,rows=total_rows,covered_candidate_CpGs=int((N>0).sum()),coordinates='hg38 one-based forward C converted to zero-based'))
 print(a['id'],a['cell_type'],a['cell_number'],'covered',int((N>0).sum()),flush=True)
def main():
 p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=4);args=p.parse_args()
 entries=[a for a in load_json(BASE/'inputs/geo_resource_catalog.json')['resources'] if a['resource']=='farlik2016' and (ROOT/'raw_data/single_cell_methylomes'/a['path']).exists() and (BASE/'provenance/geo_files'/(a['id']+'.json')).exists()]
 with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:list(pool.map(one,entries))
 print(len(entries),'Farlik references cached',flush=True)
if __name__=='__main__':main()
