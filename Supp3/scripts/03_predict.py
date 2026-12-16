"""Run the published MEnet ensemble, stress tests, and a pan39 Nanomix comparator."""
import time,sys,importlib.util
import numpy as np
from support import *
from menet_model import Ensemble

def process(sample,model):
 sid=sample['sample'];folder=ROOT/'cache'/sid;dest=folder/'menet_predictions.npz';receipt=folder/'predictions.json'
 features=load_json(folder/'features.json');assert features['output']['sha256']==sha(folder/'feature_scenarios.npz')
 inputs=dict(features=stamp(folder/'features.json'),model_sha256=sha(ROOT/'raw_data/MEnet/1927.pickle'),
  script=stamp(__file__),inference=stamp(ROOT/'scripts/menet_model.py'),policy=POLICY)
 fingerprint=digest(inputs)
 if receipt.exists() and dest.exists():
  old=load_json(receipt)
  if old['fingerprint']==fingerprint and old['output']['sha256']==sha(dest):print(sid,'prediction cache verified',flush=True);return old
 X=np.load(folder/'feature_scenarios.npz')['X'];scenarios=read_tsv(folder/'feature_scenarios.tsv')
 assert len(X)==len(scenarios)
 p,folds=model.predict(X)
 low,_=model.predict(X[:1],fill_offset=-.1);high,_=model.predict(X[:1],fill_offset=.1)
 np.savez_compressed(dest,mean=p,folds=folds,missing_minus_0p1=low[0],missing_plus_0p1=high[0],cell_labels=np.array(model.labels))
 categories={r['MinorGroup']:r['Tissue'] for _,r in model.categories.iterrows()}
 write_tsv(folder/'menet_full.tsv',[dict(sample=sid,minor_cell_type=c,major_cell_type=categories[c],fraction=float(p[0,i]),fold_min=float(folds[:,0,i].min()),fold_max=float(folds[:,0,i].max())) for i,c in enumerate(model.labels)])
 result=dict(completed_at=now(),sample=sid,fingerprint=fingerprint,inputs=inputs,device=str(model.device),output=stamp(dest),full=stamp(folder/'menet_full.tsv'))
 write_json(receipt,result)
 top=np.argsort(p[0])[-3:][::-1]
 print(sid,'MEnet:',[(model.labels[i],round(float(p[0,i]),3)) for i in top],flush=True)
 return result

def pan_fits(samples):
 # This is an additional full normal-tissue comparator. Original restricted
 # blood6/brain7 estimates remain separately available and are not overwritten.
 sys.path.insert(0,str(FIG4/'scripts'))
 spec=importlib.util.spec_from_file_location('original_nanomix_model',FIG4/'scripts/model.py')
 mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
 rows=read_tsv(FIG4/'inputs/pan39.tsv');cells=load_json(FIG4/'inputs/atlas_manifest.json')['pan39']['cell_types']
 A=np.array([[float(r[c]) for c in cells] for r in rows]);fits=[];parity=[]
 for sample in samples:
  sid=sample['sample'];z=np.load(ROOT/'cache'/sid/'molecule_CpG_counts.npz');m,n=cpg_counts(z);idx=z['cpg_pan39'];good=idx>=0
  mm=np.bincount(idx[good],weights=m[good],minlength=len(rows));nn=np.bincount(idx[good],weights=n[good],minlength=len(rows))
  if sample['domain']=='blood':
   old=np.load(FIG4/'cache'/sid/'pan39.npz');om,on=mod.aggregate(old,len(rows))
   dm=float(np.abs(mm-om).max());dn=float(np.abs(nn-on).max())
   parity.append(dict(sample=sid,maximum_methylated_count_difference=dm,maximum_total_count_difference=dn))
   if dm or dn:raise ValueError('Original Nanomix count parity failed: '+sid+f' m={dm}, n={dn}')
  fit=mod.fit_counts(A,mm,nn)
  if fit is not None:
   mod.native_parity(A,mm,nn,fit['fractions'])
   write_json(ROOT/'cache'/sid/'nanomix_pan39.json',dict(sample=sid,cells=cells,fit=mod.serializable(fit),confident_calls=int(nn.sum()),covered_markers=int((nn>0).sum())))
   for i,c in enumerate(cells):fits.append(dict(sample=sid,domain=sample['domain'],cell_type=c,fraction=float(fit['fractions'][i]),nnls_fraction=float(fit['nnls'][i])))
  print(sid,'Nanomix pan39 fit complete',flush=True)
 write_tsv(ROOT/'source_data/nanomix_pan39.tsv',fits);write_tsv(ROOT/'source_data/original_count_parity.tsv',parity)

def main():
 model=Ensemble();samples=read_tsv(ROOT/'inputs/library_inventory.tsv')
 assert model.features==(ROOT/'inputs/menet_feature_order.txt').read_text().splitlines()
 x=np.vstack([np.full(len(model.features),np.nan),np.linspace(0,1,len(model.features))]).astype(np.float32)
 x[1,::3]=np.nan
 parity=model.cpu_parity(x);assert parity<1e-5,parity
 null,fold=model.predict(x[:1]);np.savez_compressed(ROOT/'source_data/menet_null_predictions.npz',mean=null,folds=fold,cell_labels=np.array(model.labels))
 write_tsv(ROOT/'source_data/menet_null_predictions.tsv',[dict(cell_type=c,fraction=float(null[0,i]),fold_min=float(fold[:,0,i].min()),fold_max=float(fold[:,0,i].max())) for i,c in enumerate(model.labels)])
 write_json(ROOT/'provenance/inference_parity.json',dict(native_CPU_vs_batched_device_max_abs_difference=parity,device=str(model.device),
  published_architecture=model.params[0],ensemble_folds=6,imputation='Native fitted statistics with NaN-only replacement; no retraining',
  published_source=stamp(ROOT/'raw_data/MEnet/source/MEnet/models.py'),weights=stamp(ROOT/'raw_data/MEnet/1927.pickle'),inference=stamp(ROOT/'scripts/menet_model.py')))
 pending=samples.copy();finished=[]
 while pending:
  ready=[s for s in pending if (ROOT/'cache'/s['sample']/'features.json').exists()]
  if not ready:time.sleep(5);continue
  for sample in ready:finished.append(process(sample,model));pending.remove(sample)
 pan_fits(samples)
 write_json(ROOT/'provenance/predictions.json',dict(completed_at=now(),script=stamp(__file__),inference=stamp(ROOT/'scripts/menet_model.py'),
  policy=POLICY,receipts=[stamp(ROOT/'cache'/r['sample']/'predictions.json') for r in finished]))
 print('All 19 MEnet and Nanomix pan39 fits complete',flush=True)
if __name__=='__main__':main()
