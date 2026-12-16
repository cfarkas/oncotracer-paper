"""Read-level bootstrap and read downsampling; no clinical accuracy claim."""
import numpy as np
import collections
from common import *
from model import aggregate,fit_counts,objective_gradient,canonical_reads

def main():
    intervals=[];down=[];replicate_rows=[];status=[]
    qcs={(r['sample'],r['atlas']):r for r in read_tsv(ROOT/'source_data/model_qc.tsv')}
    for sample in read_tsv(ROOT/'source_data/library_inventory.tsv'):
        sid=sample['sample'];name=primary(sample);q=qcs[sid,name]
        if sample['domain']=='unresolved' or q['technical_minimum_met']!='True' or q['identifiable']!='True':
            status.append(dict(sample=sid,atlas=name,status='not_assessed',reason='Clinical domain unresolved' if sample['domain']=='unresolved' else 'Insufficient informative molecules/markers/calls or rank',bootstrap_valid=0));continue
        markers,cells,A=atlas(name);z=np.load(ROOT/'cache'/sid/f'{name}.npz');fit=load_json(ROOT/'cache'/sid/'fits.json')['models'][name];w=np.array(fit['fractions'])
        reads=canonical_reads(z);size=int(z['read_idx'].max())+1
        rng=np.random.default_rng(POLICY['seed']+int(digest(sid)[:8],16));boot=[]
        for i in range(POLICY['bootstrap_replicates']):
            weights=np.zeros(size);weights[reads]=rng.multinomial(len(reads),np.full(len(reads),1/len(reads)))
            m,n=aggregate(z,len(markers),weights=weights);other=fit_counts(A,m,n,warm=w,multistart=False)
            if other is not None and other['contrast_rank']==other['required_rank']:boot.append(other['fractions'])
        if len(boot)<.95*POLICY['bootstrap_replicates']:raise ValueError('Too few valid bootstrap fits: '+sid)
        boot=np.array(boot);np.savez_compressed(ROOT/'cache'/sid/'bootstrap.npz',fractions=boot,cell_types=np.array(cells))
        lo,hi=np.quantile(boot,[.025,.975],axis=0)
        for j,c in enumerate(cells):intervals.append(dict(sample=sid,atlas=name,cell_type=c,fraction=w[j],lower95=lo[j],upper95=hi[j],width=hi[j]-lo[j],bootstrap_unit='ONT read',valid_replicates=len(boot)))
        for fraction in [.1,.25,.5,.75,1.]:
            vals=[];nreads=max(1,round(len(reads)*fraction))
            for rep in range(POLICY['downsample_replicates'] if fraction<1 else 1):
                weights=np.zeros(size);weights[rng.choice(reads,nreads,replace=False)]=1
                m,n=aggregate(z,len(markers),weights=weights);other=fit_counts(A,m,n,warm=w,multistart=False)
                valid=other is not None and other['contrast_rank']==other['required_rank']
                tv=float(.5*np.abs(other['fractions']-w).sum()) if valid else None
                replicate_rows.append(dict(sample=sid,atlas=name,retained_fraction=fraction,replicate=rep,reads=nreads,covered_markers=int((n>0).sum()),identifiable=valid,total_variation='' if tv is None else tv))
                if tv is not None:vals.append(tv)
            down.append(dict(sample=sid,atlas=name,retained_fraction=fraction,reads=nreads,valid_replicates=len(vals),
                median_total_variation=float(np.median(vals)) if vals else '',p95_total_variation=float(np.quantile(vals,.95)) if vals else ''))
        status.append(dict(sample=sid,atlas=name,status='completed',reason='Read-bootstrap intervals and technical subsampling only',bootstrap_valid=len(boot)))
        print(sid,'bootstrap/downsampling complete; widest CI',round(float(np.max(hi-lo)),3),flush=True)
    write_tsv(ROOT/'source_data/bootstrap_intervals.tsv',intervals);write_tsv(ROOT/'source_data/downsampling.tsv',down)
    write_tsv(ROOT/'source_data/downsampling_replicates.tsv',replicate_rows);write_tsv(ROOT/'source_data/stability_status.tsv',status)
    # Independent synthetic mixtures verify optimizer/noise behavior, not biology.
    simulations=[];vectors=[];rng=np.random.default_rng(POLICY['seed'])
    for name in ['blood6','brain_tian']:
        _,cells,A=atlas(name);ix=rng.choice(len(A),1000,replace=False);a=A[ix]
        for rep in range(30):
            truth=rng.dirichlet(np.ones(len(cells)));n=np.repeat(20,len(a));m=rng.binomial(n,a@truth);f=fit_counts(a,m,n)
            loss_truth=objective_gradient(truth,a,m,n)[0]
            noiseless=fit_counts(a,np.round(100000*(a@truth)),np.repeat(100000,len(a)))
            simulations.append(dict(atlas=name,replicate=rep,mean_absolute_error=float(np.mean(abs(f['fractions']-truth))),maximum_absolute_error=float(max(abs(f['fractions']-truth))),converged=f['converged'],
                fitted_loss_minus_truth_loss=f['negative_log_likelihood_per_call']-loss_truth,noiseless_maximum_absolute_error=float(max(abs(noiseless['fractions']-truth)))))
            for j,c in enumerate(cells):vectors.append(dict(atlas=name,replicate=rep,cell_type=c,true_fraction=truth[j],estimated_fraction=f['fractions'][j]))
    write_tsv(ROOT/'source_data/synthetic_mixture_recovery.tsv',simulations)
    write_tsv(ROOT/'source_data/synthetic_mixture_vectors.tsv',vectors)
    write_json(ROOT/'provenance/stability.json',dict(completed_at=now(),script=stamp(__file__),model=stamp(ROOT/'scripts/model.py'),policy=POLICY,
        biological_validation=False,bootstrap='Resample independent read IDs with replacement; keep all CpGs from each sampled read together',
        downsampling='Subsample read IDs without replacement; compare to the full-data estimate, not ground truth',
        simulation='Binomial draws under the fitted model family; excludes reference mismatch, correlated molecules and cancer biology',
        results=[stamp(ROOT/'source_data'/f) for f in ['bootstrap_intervals.tsv','downsampling.tsv','synthetic_mixture_recovery.tsv']]))
if __name__=='__main__':main()
