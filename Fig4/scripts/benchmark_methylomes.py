"""Benchmark compatible estimators against each reference on identical evidence.

Known-mixture recovery is explicitly within-reference simulation, not validation
against patient cell fractions. Independent studies and algorithm families are
kept distinct for subsequent consensus. Missing measurements stay missing.
"""
import argparse,collections,concurrent.futures,gzip,os,subprocess,time,traceback
import numpy as np
from benchmark_common import *
from benchmark_models import METHODS,PYTHON_METHODS,R_METHODS,fit,native
POLICY=load_json(BENCH/'inputs/policy.json')

def source_evidence(sample,atlas):
 sid=sample['sample'];aid=atlas['id'];markers=read_tsv(atlas['path']);k=len(markers)
 if aid in ('blood6','pan39','brain_tian','brain_lee'):
  path=ROOT/'cache'/sid/(aid+'.npz')
  if not path.exists():
   # Supplement 3 has pan39 read/CpG evidence for CNS too.
   source=PAPER/'Supp3/cache'/sid/'molecule_CpG_counts.npz';z=np.load(source);idx=z['cpg_pan39'][z['cpg_idx']];good=idx>=0
   out=dict(read_idx=z['read_idx'][good],marker_idx=idx[good])
   for t,shift in [(70,0),(80,2),(90,4)]:out['n'+str(t)]=((z['flags'][good]>>shift)&1).astype(float);out['m'+str(t)]=((z['flags'][good]>>(shift+1))&1).astype(float)
   return out,stamp(source)
  z=dict(np.load(path));return z,stamp(path)
 path=BENCH/'cache'/sid/'array_calls.npz';z=np.load(path);coords={tuple((c,int(s))):i for i,(c,s,e) in enumerate(line.split() for line in (BENCH/'inputs/array_markers.bed').read_text().splitlines())}
 mapp=np.full(len(coords),-1,dtype=np.int32)
 for i,r in enumerate(markers):mapp[coords[r['chrom'],int(r['start'])]]=i
 idx=mapp[z['cpg_idx']];good=idx>=0;out=dict(read_idx=z['read_idx'][good],marker_idx=idx[good])
 for t,shift in [(70,0),(80,2),(90,4)]:out['n'+str(t)]=((z['flags'][good]>>shift)&1).astype(float);out['m'+str(t)]=((z['flags'][good]>>(shift+1))&1).astype(float)
 return out,stamp(path)

def counts(z,k,weights=None,threshold=80):
 weight=1 if weights is None else weights[z['read_idx']]
 m=np.bincount(z['marker_idx'],weights=z['m'+str(threshold)]*weight,minlength=k)
 n=np.bincount(z['marker_idx'],weights=z['n'+str(threshold)]*weight,minlength=k)
 return m,n

def prepare_job(sample,atlas):
 sid=sample['sample'];aid=atlas['id'];directory=BENCH/'cache'/sid/aid;directory.mkdir(parents=True,exist_ok=True)
 markers=read_tsv(atlas['path']);A=np.array([[float(r[c]) for c in atlas['cells']] for r in markers]);z,source=source_evidence(sample,atlas)
 inputs=dict(source=source,atlas_sha256=sha(atlas['path']),policy=POLICY,script_sha256=sha(__file__),models_sha256=sha(ROOT/'scripts/benchmark_models.py'),R_adapter_sha256=sha(ROOT/'scripts/benchmark_r_methods.R'),native_nanomix_sha256=sha(ROOT/'scripts/model.py'))
 fingerprint=digest(inputs);receipt=directory/'fits.json';output=directory/'predictions.npz'
 if receipt.exists() and output.exists():
  previous=load_json(receipt)
  if previous['fingerprint']==fingerprint and previous['output']['sha256']==sha(output):return directory,None,previous
 k=len(markers);m,n=counts(z,k);reads=np.unique(z['read_idx'][z['n80']>0]);size=int(z['read_idx'].max())+1 if len(z['read_idx']) else 0
 observed=n>0;rank=int(np.linalg.matrix_rank(A[observed,1:]-A[observed,:1])) if observed.any() else 0
 qc=dict(informative_reads=len(reads),covered_markers=int(observed.sum()),total_markers=k,confident_calls=int(n.sum()),contrast_rank=rank,required_rank=A.shape[1]-1)
 eligible=len(reads)>=POLICY['min_informative_reads'] and observed.sum()>=POLICY['min_observed_markers'] and n.sum()>=POLICY['min_confident_calls'] and rank==A.shape[1]-1
 qc['evidence_gate_passed']=bool(eligible)
 rng=np.random.default_rng(POLICY['seed']+int(digest(sid+'::'+aid)[:8],16));Ms=[];Ns=[];scenarios=[];truths=[]
 def add(kind,mm,nn,rep=0,fold=-1):
  scenarios.append(dict(scenario=kind,replicate=rep,holdout_fold=fold));Ms.append(np.asarray(mm,dtype=np.float32));Ns.append(np.asarray(nn,dtype=np.float32))
 add('full',m,n)
 for t in [70,90]:mm,nn=counts(z,k,threshold=t);add('confidence_'+str(t),mm,nn)
 if eligible:
  fold_ids=np.array([int(digest(r['chrom']+':'+str(int(r['start'])//1000000))[:8],16)%POLICY['marker_holdout_folds'] for r in markers])
  for fold in range(POLICY['marker_holdout_folds']):
   mm=m.copy();nn=n.copy();mm[fold_ids==fold]=0;nn[fold_ids==fold]=0;add('marker_holdout',mm,nn,fold=fold)
  for rep in range(POLICY['synthetic_recovery_replicates']):
   w=rng.dirichlet(np.ones(A.shape[1]));
   if rep%2==0:w[rep%A.shape[1]]=0;w/=w.sum()
   truth=rng.binomial(n.astype(int),np.clip(A@w,0,1));add('within_reference_simulation',truth,n,rep=rep);truths.append(w)
  for rep in range(POLICY['bootstrap_replicates']):
   weights=np.zeros(size);weights[reads]=rng.multinomial(len(reads),np.full(len(reads),1/len(reads)));mm,nn=counts(z,k,weights);add('read_bootstrap',mm,nn,rep)
  for rep in range(POLICY['half_read_replicates']):
   weights=np.zeros(size);weights[rng.choice(reads,max(1,round(len(reads)*.5)),replace=False)]=1;mm,nn=counts(z,k,weights);add('half_reads',mm,nn,rep)
 else:fold_ids=np.full(k,-1)
 M=np.stack(Ms);N=np.stack(Ns);np.savez_compressed(directory/'scenario_counts.npz',methylated=M,total=N,truth=np.array(truths),fold_ids=fold_ids)
 write_tsv(directory/'scenarios.tsv',scenarios)
 # Interoperable files preserve each scenario's missing-marker mask through N=0.
 for filename,arr in [('methylated.tsv.gz',M),('total.tsv.gz',N)]:
  with gzip.open(directory/filename,'wt') as f:np.savetxt(f,arr,fmt='%.0f',delimiter='\t',header='\t'.join('m'+str(i) for i in range(k)),comments='')
 write_tsv(directory/'reference.tsv',[dict(marker_id=r['marker_id'],**{c:float(v) for c,v in zip(atlas['cells'],a)}) for r,a in zip(markers,A)])
 job=dict(root=str(ROOT),sample=sid,atlas=aid,methods=R_METHODS,seed=POLICY['seed'],reference=str(directory/'reference.tsv'),methylated=str(directory/'methylated.tsv.gz'),total=str(directory/'total.tsv.gz'),scenarios=str(directory/'scenarios.tsv'),output=str(directory/'R_predictions.tsv'))
 write_json(directory/'R_job.json',job)
 return directory,dict(A=A,M=M,N=N,inputs=inputs,fingerprint=fingerprint,qc=qc,scenarios=scenarios),None

def process(pair):
 sample,atlas=pair;sid=sample['sample'];aid=atlas['id'];directory,data,cached=prepare_job(sample,atlas)
 if cached:print(sid,aid,'verified cached benchmark',flush=True);return cached
 print(sid,aid,'benchmark',len(data['scenarios']),'scenarios;',data['qc']['covered_markers'],'observed markers',flush=True)
 methods=list(METHODS);P=np.full((len(methods),len(data['M']),len(atlas['cells'])),np.nan);errors=[]
 # Launch native R fits while Python evaluates the same methylation evidence.
 log=(directory/'R_run.log').open('w');env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
 rp=subprocess.Popen(['/usr/bin/Rscript',str(ROOT/'scripts/benchmark_r_methods.R'),str(directory/'R_job.json')],stdout=log,stderr=subprocess.STDOUT,env=env)
 try:
  for j,method in enumerate(methods):
   if method not in PYTHON_METHODS:continue
   for i,(m,n) in enumerate(zip(data['M'],data['N'])):
    try:P[j,i]=fit(method,data['A'],m,n,warm=P[j,0] if i and np.isfinite(P[j,0]).all() else None)
    except Exception as exc:errors.append(dict(method=method,scenario_index=i,error=str(exc)))
  code=rp.wait()
 finally:
  if rp.poll() is None:rp.terminate();rp.wait()
  log.close()
 if code:
  text=(directory/'R_run.log').read_text()[-3000:]
  errors.extend(dict(method=method,scenario_index=-1,error='R adapter failure: '+text) for method in R_METHODS)
 else:
  for row in read_tsv(directory/'R_predictions.tsv'):
   j=methods.index(row['method']);i=int(row['scenario_index'])
   if row['status']=='completed':P[j,i]=[float(row['f'+str(c)]) for c in range(len(atlas['cells']))]
   else:errors.append(dict(method=row['method'],scenario_index=i,error=row['error']))
 output=directory/'predictions.npz';np.savez_compressed(output,fractions=P,methods=np.array(methods),cell_types=np.array(atlas['cells']))
 write_tsv(directory/'fit_errors.tsv',errors,['method','scenario_index','error'])
 result=dict(completed_at=now(),sample=sid,domain=sample['domain'],atlas=aid,reference_family=atlas['source_family'],fingerprint=data['fingerprint'],inputs=data['inputs'],qc=data['qc'],scenarios=len(data['M']),
  output=stamp(output),counts=stamp(directory/'scenario_counts.npz'),scenario_metadata=stamp(directory/'scenarios.tsv'),errors=len(errors),full_fits=int(np.isfinite(P[:,0]).all(axis=1).sum()))
 write_json(directory/'fits.json',result);print(sid,aid,result['full_fits'],'/',len(methods),'full fits complete',flush=True);return result

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--sample',action='append');parser.add_argument('--atlas',action='append');parser.add_argument('--workers',type=int,default=POLICY['workers']);args=parser.parse_args()
 samples=read_tsv(ROOT/'source_data/library_inventory.tsv');atlases=load_json(BENCH/'inputs/atlas_manifest.json');pairs=[]
 for s in samples:
  if args.sample and s['sample'] not in args.sample:continue
  for a in atlases:
   if args.atlas and a['id'] not in args.atlas:continue
   if a['domain'] in (s['domain'],'pan_tissue'):pairs.append((s,a))
 # Smaller panels first expose adapter/input issues early.
 pairs.sort(key=lambda p:(p[1]['markers'],p[0]['sample']))
 receipts=[];failures=[]
 with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
  futures={pool.submit(process,p):p for p in pairs}
  for future in concurrent.futures.as_completed(futures):
   s,a=futures[future]
   try:receipts.append(future.result())
   except Exception as exc:failures.append(dict(sample=s['sample'],atlas=a['id'],error=str(exc),traceback=traceback.format_exc()));print('FAILED',s['sample'],a['id'],str(exc),flush=True)
 write_json(BENCH/'provenance/benchmark_execution.json',dict(completed_at=now(),script=stamp(__file__),models=stamp(ROOT/'scripts/benchmark_models.py'),R_adapter=stamp(ROOT/'scripts/benchmark_r_methods.R'),policy=POLICY,
  selected_jobs=len(pairs),completed_jobs=len(receipts),failures=failures,methods=METHODS,biological_accuracy_validated=False))
 if failures:raise RuntimeError(f'{len(failures)} reference/sample jobs failed; see provenance/benchmark_execution.json')
 print('Completed',len(receipts),'reference/sample combinations',flush=True)
if __name__=='__main__':main()
