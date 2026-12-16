"""Create native MEnet inputs and whole-read resampling scenarios."""
import time
import numpy as np
from support import *

def process(sample):
 sid=sample['sample'];folder=ROOT/'cache'/sid;source=folder/'molecule_CpG_counts.npz';receipt=folder/'features.json';dest=folder/'feature_scenarios.npz'
 extraction=load_json(folder/'extraction.json');assert extraction['output']['sha256']==sha(source)
 inputs=dict(extraction=stamp(folder/'extraction.json'),counts=stamp(source),features=stamp(ROOT/'inputs/menet_regions.tsv'),
  policy=POLICY,script=stamp(__file__),support=stamp(ROOT/'scripts/support.py'))
 fingerprint=digest(inputs)
 if receipt.exists() and dest.exists():
  old=load_json(receipt)
  if old['fingerprint']==fingerprint and old['output']['sha256']==sha(dest):return old
 z=np.load(source);features=read_tsv(ROOT/'inputs/menet_regions.tsv');nfeat=len(features)
 reads=informative_reads(z);size=int(z['read_idx'].max())+1 if len(z['read_idx']) else 0
 rng=np.random.default_rng(POLICY['seed']+int(digest(sid)[:8],16));vectors=[];scenarios=[]
 def add(kind,rep=0,fraction=1.,threshold=80,weights=None,weighted=False):
  x,meta=feature_vector(z,nfeat,threshold,weights,weighted)
  if kind=='sex_chromosomes_masked':x[np.array([r['chrom'] in ('chrX','chrY') for r in features])]=np.nan
  vectors.append(x.astype(np.float32));scenarios.append(dict(scenario=kind,replicate=rep,retained_fraction=fraction,
    observed_feature_fraction=float(np.isfinite(x).mean()),**meta))
 for kind,threshold,weighted in [('full',80,False),('confidence_70',70,False),('confidence_90',90,False),('count_weighted',80,True),('sex_chromosomes_masked',80,False)]:add(kind,threshold=threshold,weighted=weighted)
 # Whole molecules, not CpG observations, are resampled.
 if len(reads):
  for rep in range(POLICY['bootstrap_replicates']):
   w=np.zeros(size);w[reads]=rng.multinomial(len(reads),np.full(len(reads),1/len(reads)))
   add('bootstrap',rep=rep,weights=w)
  for fraction in POLICY['downsampling_fractions']:
   if fraction==1:continue
   retained=max(1,round(len(reads)*fraction))
   for rep in range(POLICY['downsampling_replicates']):
    w=np.zeros(size);w[rng.choice(reads,retained,replace=False)]=1
    add('downsample',rep=rep,fraction=fraction,weights=w)
 x=np.stack(vectors);assert np.all((x[np.isfinite(x)]>=0)&(x[np.isfinite(x)]<=1))
 np.savez_compressed(dest,X=x)
 write_tsv(folder/'feature_scenarios.tsv',scenarios)
 result=dict(completed_at=now(),sample=sid,fingerprint=fingerprint,inputs=inputs,informative_reads=len(reads),
  output=stamp(dest),scenarios=stamp(folder/'feature_scenarios.tsv'),n_scenarios=len(scenarios),n_features=nfeat)
 write_json(receipt,result);print(sid,'prepared',len(scenarios),'scenarios;',len(reads),'independent reads',flush=True);return result

def main():
 pending=read_tsv(ROOT/'inputs/library_inventory.tsv');finished=[]
 while pending:
  ready=[s for s in pending if (ROOT/'cache'/s['sample']/'extraction.json').exists()]
  if not ready:time.sleep(5);continue
  for sample in ready:
   finished.append(process(sample));pending.remove(sample)
 write_json(ROOT/'provenance/features.json',dict(completed_at=now(),script=stamp(__file__),policy=POLICY,
  receipts=[stamp(ROOT/'cache'/r['sample']/'features.json') for r in finished]))
 print('All 19 scenario matrices complete',flush=True)
if __name__=='__main__':main()
