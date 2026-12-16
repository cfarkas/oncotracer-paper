"""Compare read stability after alignment to four shared blood output groups.

Recreate the original Nanomix read subsets from the saved policy, including RNG
advancement through bootstraps, and verify their full-taxonomy distances. No
original fits or source tables are changed.
"""
import sys,importlib.util
import numpy as np
from support import *

def main():
 sys.path.insert(0,str(FIG4/'scripts'))
 spec=importlib.util.spec_from_file_location('original_model',FIG4/'scripts/model.py')
 mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
 from common import atlas

 original_policy=load_json(FIG4/'inputs/policy.json')
 samples=[s for s in read_tsv(ROOT/'inputs/library_inventory.tsv') if s['domain']=='blood']
 labels=load_json(ROOT/'inputs/menet_model_manifest.json')['cell_labels']
 cats={r['MinorGroup']:r['Tissue'] for r in load_json(ROOT/'inputs/menet_model_manifest.json')['categories']}
 groups=['B lineage','T lineage','NK cells','Remaining reference contributions']
 G=np.array([[float((0 if cats[c]=='B-cells' else 1 if cats[c] in ('CD4+T-cells','CD8+T-cells') else 2 if cats[c]=='NK-cells' else 3)==j) for j in range(4)] for c in labels])
 markers,cells,A=atlas('blood6')
 BG=np.array([[float((0 if c=='B-cell' else 1 if c=='T-cell' else 2 if c=='NK-cell' else 3)==j) for j in range(4)] for c in cells])
 original={(r['sample'],float(r['retained_fraction']),int(r['replicate'])):r for r in read_tsv(FIG4/'source_data/downsampling_replicates.tsv')}
 results=[];summaries=[];parity=[];folds_rows=[]
 for s in samples:
  sid=s['sample'];z=np.load(FIG4/'cache'/sid/'blood6.npz');fit=load_json(FIG4/'cache'/sid/'fits.json')['models']['blood6'];w=np.array(fit['fractions'])
  reads=mod.canonical_reads(z);size=int(z['read_idx'].max())+1
  rng=np.random.default_rng(original_policy['seed']+int(digest(sid)[:8],16))
  for _ in range(original_policy['bootstrap_replicates']):rng.multinomial(len(reads),np.full(len(reads),1/len(reads)))
  maximum_parity=0.;nm=[]
  for fraction in POLICY['downsampling_fractions']:
   retained=max(1,round(len(reads)*fraction))
   for rep in range(POLICY['downsampling_replicates'] if fraction<1 else 1):
    weights=np.zeros(size);weights[rng.choice(reads,retained,replace=False)]=1
    m,n=mod.aggregate(z,len(markers),weights=weights);other=mod.fit_counts(A,m,n,warm=w,multistart=False)
    valid=other is not None and other['contrast_rank']==other['required_rank']
    prev=original[sid,fraction,rep];assert valid==(prev['identifiable']=='True')
    if not valid:continue
    full_tv=float(.5*abs(other['fractions']-w).sum());maximum_parity=max(maximum_parity,abs(full_tv-float(prev['total_variation'])))
    value=float(.5*abs(other['fractions']@BG-w@BG).sum())
    row=dict(sample=sid,method='Nanomix',retained_fraction=fraction,replicate=rep,total_variation=value)
    for j,c in enumerate(groups):row[c]=float((other['fractions']@BG)[j])
    results.append(row);nm.append(row)
  assert maximum_parity<1e-7,(sid,maximum_parity)
  parity.append(dict(sample=sid,maximum_full_taxonomy_TV_difference=maximum_parity))
  mz=np.load(ROOT/'cache'/sid/'menet_predictions.npz');p=mz['mean']@G;fs=mz['folds'][:,0]@G
  for j,c in enumerate(groups):folds_rows.append(dict(sample=sid,shared_group=c,fraction=float(p[0,j]),fold_min=float(fs[:,j].min()),fold_max=float(fs[:,j].max())))
  mr=[]
  for i,r in enumerate(read_tsv(ROOT/'cache'/sid/'feature_scenarios.tsv')):
   if r['scenario'] not in ('downsample','full'):continue
   row=dict(sample=sid,method='MEnet',retained_fraction=float(r['retained_fraction']),replicate=int(r['replicate']),total_variation=float(.5*abs(p[i]-p[0]).sum()))
   for j,c in enumerate(groups):row[c]=float(p[i,j])
   results.append(row);mr.append(row)
  for method,rows in [('Nanomix',nm),('MEnet',mr)]:
   for fraction in POLICY['downsampling_fractions']:
    vals=[r['total_variation'] for r in rows if r['retained_fraction']==fraction]
    summaries.append(dict(sample=sid,method=method,retained_fraction=fraction,valid_replicates=len(vals),
      median_total_variation=float(np.median(vals)),p95_total_variation=float(np.quantile(vals,.95))))
  print(sid,'shared-lineage read stability complete; original subset parity',maximum_parity,flush=True)
 write_tsv(ROOT/'source_data/shared_lineage_downsampling_replicates.tsv',results)
 write_tsv(ROOT/'source_data/shared_lineage_downsampling.tsv',summaries)
 write_tsv(ROOT/'source_data/shared_lineage_fold_ranges.tsv',folds_rows)
 write_tsv(ROOT/'source_data/nanomix_downsampling_parity.tsv',parity)
 write_json(ROOT/'provenance/shared_stability.json',dict(completed_at=now(),script=stamp(__file__),original_model=stamp(FIG4/'scripts/model.py'),
  policy=POLICY,groups=groups,interpretation='Common output taxonomy, each method using its own informative reads and reference. Read-subset stability is not accuracy.',
  outputs=[stamp(ROOT/'source_data'/n) for n in ['shared_lineage_downsampling.tsv','shared_lineage_downsampling_replicates.tsv','shared_lineage_fold_ranges.tsv','nanomix_downsampling_parity.tsv']]))
if __name__=='__main__':main()
