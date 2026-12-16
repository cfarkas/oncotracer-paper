"""Run the unchanged nine-method native benchmark on new single-cell references."""
import argparse,concurrent.futures,traceback
import numpy as np
import benchmark_methylomes as scientific
import parallel_methylome_benchmark as parallel
from benchmark_common import *
BASE=ROOT/'single_cell'

def source_evidence(sample,atlas):
 path=BASE/'cache'/sample['sample']/'array_calls.npz';receipt=BASE/'cache'/sample['sample']/'array_extraction.json'
 z=np.load(path);coords={(c,int(s)):i for i,(c,s,e) in enumerate(line.split() for line in (BASE/'inputs/array_markers.bed').read_text().splitlines())}
 markers=read_tsv(atlas['path']);mapping=np.full(len(coords),-1,dtype=np.int32)
 bychrom={c:np.array([(p,j) for (ch,p),j in coords.items() if ch==c],dtype=np.int64) for c in {ch for ch,p in coords}}
 for i,r in enumerate(markers):
  if 'region_start' in r:
   start,end=int(r['region_start']),int(r['region_end'])
   positions=bychrom[r['chrom']]
   lo=np.searchsorted(positions[:,0],start,side='right');hi=np.searchsorted(positions[:,0],end-1,side='left');indices=positions[lo:hi,1]
   if (mapping[indices]>=0).any():raise ValueError('Overlapping reference regions double count CpGs')
   mapping[indices]=i
  else:mapping[coords[r['chrom'],int(r['start'])]]=i
 idx=mapping[z['cpg_idx']];good=idx>=0;out=dict(read_idx=z['read_idx'][good],marker_idx=idx[good])
 for t,shift in [(70,0),(80,2),(90,4)]:
  out['n'+str(t)]=((z['flags'][good]>>shift)&1).astype(float);out['m'+str(t)]=((z['flags'][good]>>(shift+1))&1).astype(float)
 return out,dict(stamp(path),loader_sha256=sha(__file__),extraction_receipt_sha256=sha(receipt),marker_candidates_sha256=sha(BASE/'inputs/array_markers.bed'))
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workers',type=int,default=3);p.add_argument('--r-workers',type=int,default=12);p.add_argument('--batch-size',type=int,default=8);p.add_argument('--atlas',action='append');args=p.parse_args()
 atlases=load_json(BASE/'inputs/atlas_manifest.json');samples=read_tsv(ROOT/'source_data/library_inventory.tsv')
 pairs=[(s,a) for s in samples for a in atlases if a['domain'] in (s['domain'],'pan_tissue') and (not args.atlas or a['id'] in args.atlas)]
 scientific.source_evidence=source_evidence;results=[];failed=[]
 with concurrent.futures.ThreadPoolExecutor(max_workers=args.r_workers) as rpool:
  with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
   futures={pool.submit(parallel.process,pair,rpool,args.batch_size):pair for pair in sorted(pairs,key=lambda p:(p[1]['markers'],p[0]['sample']))}
   for future in concurrent.futures.as_completed(futures):
    s,a=futures[future]
    try:results.append(future.result())
    except Exception as e:failed.append(dict(sample=s['sample'],atlas=a['id'],error=str(e),traceback=traceback.format_exc()));print('FAILED',s['sample'],a['id'],str(e),flush=True)
 write_json(BASE/'provenance/benchmark_execution.json',dict(completed_at=now(),script=stamp(__file__),reference_manifest=stamp(BASE/'inputs/atlas_manifest.json'),native_generator=stamp(scientific.__file__),executor=stamp(parallel.__file__),selected_jobs=len(pairs),completed_jobs=len(results),failures=failed,policy=scientific.POLICY,patient_label_training=False,biological_accuracy_validated=False))
 if failed:raise RuntimeError('Single-cell benchmark failures; see receipt')
 print('Completed',len(results),'single-cell reference/sample pairs',flush=True)
if __name__=='__main__':main()
