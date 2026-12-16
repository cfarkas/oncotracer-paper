"""Parallel execution of unchanged, deterministic benchmark scenarios.

The original benchmark_methylomes.py remains the scientific scenario generator.
R shards use the unchanged native adapter, with seed offsets that reproduce its
serial scenario seeds exactly. Numerical methods and resample counts do not change.
"""
import argparse, concurrent.futures, gzip, os, subprocess, traceback
import numpy as np
import benchmark_methylomes as scientific
from benchmark_common import *
from benchmark_models import METHODS, PYTHON_METHODS, R_METHODS, fit
POLICY=scientific.POLICY


def r_shard(directory, start, stop):
    job=load_json(directory/'R_job.json');z=np.load(directory/'scenario_counts.npz')
    dest=directory/'R_shards'/f'{start:03d}_{stop:03d}';dest.mkdir(parents=True,exist_ok=True)
    for filename,key in [('methylated.tsv.gz','methylated'),('total.tsv.gz','total')]:
        with gzip.open(dest/filename,'wt') as f:
            np.savetxt(f,z[key][start:stop],fmt='%.0f',delimiter='\t',
                       header='\t'.join('m'+str(i) for i in range(z[key].shape[1])),comments='')
    write_tsv(dest/'scenarios.tsv',read_tsv(directory/'scenarios.tsv')[start:stop])
    subjob=dict(job,seed=job['seed']+start,methylated=str(dest/'methylated.tsv.gz'),total=str(dest/'total.tsv.gz'),
                scenarios=str(dest/'scenarios.tsv'),output=str(dest/'predictions.tsv'))
    write_json(dest/'job.json',subjob)
    with (dest/'run.log').open('w') as log:
        run=subprocess.run(['/usr/bin/Rscript',str(ROOT/'scripts/benchmark_r_methods.R'),str(dest/'job.json')],
                           stdout=log,stderr=subprocess.STDOUT,
                           env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'))
    if run.returncode:
        raise RuntimeError('Native R batch failed: '+str(dest)+' '+(dest/'run.log').read_text()[-1000:])
    rows=read_tsv(dest/'predictions.tsv')
    if len(rows)!=(stop-start)*len(R_METHODS):raise ValueError('Incomplete R batch output')
    for r in rows:r['scenario_index']=int(r['scenario_index'])+start
    write_json(dest/'receipt.json',dict(start=start,stop=stop,seed_offset=start,job=stamp(dest/'job.json'),
                                      output=stamp(dest/'predictions.tsv'),native_adapter=stamp(ROOT/'scripts/benchmark_r_methods.R')))
    return rows,stamp(dest/'receipt.json')


def needs_repair(directory):
    path=directory/'fit_errors.tsv'
    return path.exists() and any('R adapter failure:' in r['error'] for r in read_tsv(path))


def process(pair,rpool,batch_size):
    sample,atlas=pair;directory,data,cached=scientific.prepare_job(sample,atlas)
    if cached and not needs_repair(directory):
        print(sample['sample'],atlas['id'],'verified cached benchmark',flush=True);return cached
    if cached:
        counts=np.load(directory/'scenario_counts.npz');markers=read_tsv(atlas['path'])
        data=dict(A=np.array([[float(r[c]) for c in atlas['cells']] for r in markers]),
                  M=counts['methylated'],N=counts['total'],scenarios=read_tsv(directory/'scenarios.tsv'),
                  inputs=cached['inputs'],fingerprint=cached['fingerprint'],qc=cached['qc'])
        P=np.load(directory/'predictions.npz')['fractions'].copy()
        errors=[r for r in read_tsv(directory/'fit_errors.tsv') if r['method'] in PYTHON_METHODS]
    else:
        P=np.full((len(METHODS),len(data['M']),len(atlas['cells'])),np.nan);errors=[]
    print(sample['sample'],atlas['id'],'parallel R benchmark:',len(data['M']),'scenarios',flush=True)
    futures=[rpool.submit(r_shard,directory,start,min(start+batch_size,len(data['M']))) for start in range(0,len(data['M']),batch_size)]
    methods=list(METHODS)
    if not cached:
        for j,method in enumerate(methods):
            if method not in PYTHON_METHODS:continue
            for i,(m,n) in enumerate(zip(data['M'],data['N'])):
                try:P[j,i]=fit(method,data['A'],m,n,warm=P[j,0] if i and np.isfinite(P[j,0]).all() else None)
                except Exception as exc:errors.append(dict(method=method,scenario_index=i,error=str(exc)))
    rows=[];shards=[]
    for future in concurrent.futures.as_completed(futures):
        batch,receipt=future.result();rows.extend(batch);shards.append(receipt)
    rows.sort(key=lambda r:(int(r['scenario_index']),methods.index(r['method'])))
    for row in rows:
        j=methods.index(row['method']);i=int(row['scenario_index'])
        if row['status']=='completed':P[j,i]=[float(row['f'+str(c)]) for c in range(len(atlas['cells']))]
        else:
            P[j,i]=np.nan;errors.append(dict(method=row['method'],scenario_index=i,error=row['error']))
    write_tsv(directory/'R_predictions.tsv',rows)
    output=directory/'predictions.npz';np.savez_compressed(output,fractions=P,methods=np.array(methods),cell_types=np.array(atlas['cells']))
    write_tsv(directory/'fit_errors.tsv',errors,['method','scenario_index','error'])
    result=dict(completed_at=now(),sample=sample['sample'],domain=sample['domain'],atlas=atlas['id'],reference_family=atlas['source_family'],
                fingerprint=data['fingerprint'],inputs=data['inputs'],qc=data['qc'],scenarios=len(data['M']),output=stamp(output),
                counts=stamp(directory/'scenario_counts.npz'),scenario_metadata=stamp(directory/'scenarios.tsv'),
                errors=len(errors),full_fits=int(np.isfinite(P[:,0]).all(axis=1).sum()),
                execution_runner=stamp(__file__),R_batches=shards,seed_equivalence='subjob seed = original seed + zero-based first scenario')
    write_json(directory/'fits.json',result)
    print(sample['sample'],atlas['id'],result['full_fits'],'/',len(METHODS),'full fits complete',flush=True)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--sample',action='append');parser.add_argument('--atlas',action='append')
    parser.add_argument('--workers',type=int,default=POLICY['workers']);parser.add_argument('--r-workers',type=int,default=8)
    parser.add_argument('--batch-size',type=int,default=4);parser.add_argument('--repair-only',action='store_true');args=parser.parse_args()
    if min(args.workers,args.r_workers,args.batch_size)<1:parser.error('Worker and batch counts must be positive')
    pairs=[]
    for s in read_tsv(ROOT/'source_data/library_inventory.tsv'):
        for a in load_json(BENCH/'inputs/atlas_manifest.json'):
            if a['domain'] not in (s['domain'],'pan_tissue'):continue
            if args.sample and s['sample'] not in args.sample:continue
            if args.atlas and a['id'] not in args.atlas:continue
            if args.repair_only and not needs_repair(BENCH/'cache'/s['sample']/a['id']):continue
            pairs.append((s,a))
    pairs.sort(key=lambda p:(p[1]['markers'],p[0]['sample']))
    results=[];failures=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.r_workers) as rpool:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures={pool.submit(process,p,rpool,args.batch_size):p for p in pairs}
            for future in concurrent.futures.as_completed(futures):
                s,a=futures[future]
                try:results.append(future.result())
                except Exception as exc:
                    failures.append(dict(sample=s['sample'],atlas=a['id'],error=str(exc),traceback=traceback.format_exc()))
                    print('FAILED',s['sample'],a['id'],str(exc),flush=True)
    write_json(BENCH/'provenance/parallel_execution.json',dict(completed_at=now(),execution_runner=stamp(__file__),
         scientific_generator=stamp(scientific.__file__),native_adapter=stamp(ROOT/'scripts/benchmark_r_methods.R'),
         workers=args.workers,R_workers=args.r_workers,batch_size=args.batch_size,selected_jobs=len(pairs),completed_jobs=len(results),failures=failures,
         methods=METHODS,policy=POLICY,biological_accuracy_validated=False))
    if failures:raise RuntimeError('Parallel benchmark failures; see provenance/parallel_execution.json')
    print('Completed',len(results),'reference/sample combinations',flush=True)
if __name__=='__main__':main()
