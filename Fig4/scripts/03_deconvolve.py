"""Fit every available atlas/domain; retain diagnostic and sensitivity outputs."""
import numpy as np
from common import *
from model import fit_counts,aggregate,native_parity,serializable

def main():
    fractions=[];qc=[];sensitivity=[];parities=[]
    for sample in read_tsv(ROOT/'source_data/library_inventory.tsv'):
        sid=sample['sample'];allfits={}
        for name in models_for(sample):
            markers,cells,A=atlas(name);z=np.load(ROOT/'cache'/sid/f'{name}.npz');m,n=aggregate(z,len(markers));fit=fit_counts(A,m,n)
            allfits[name]=serializable(fit)
            count_reads=len(np.unique(z['read_idx'][z['n80']>0]));count_markers=int((n>0).sum());count_calls=int(n.sum())
            enough=count_reads>=POLICY['min_reads'] and count_markers>=POLICY['min_markers'] and count_calls>=POLICY['min_calls']
            identifiable=fit is not None and fit['contrast_rank']==fit['required_rank']
            qc.append(dict(library_id=sample['library_id'],sample=sid,domain=sample['domain'],atlas=name,primary_atlas=name==primary(sample),
                informative_reads=count_reads,covered_markers=count_markers,total_markers=len(markers),marker_coverage_percent=100*count_markers/len(markers),
                confident_CpG_calls=count_calls,technical_minimum_met=enough,identifiable=identifiable,
                contrast_rank='' if fit is None else fit['contrast_rank'],condition_number='' if fit is None or fit['condition_number'] is None else fit['condition_number'],
                weighted_RMSE='' if fit is None else fit['weighted_RMSE'],converged=fit is not None and fit['converged']))
            if fit is None:continue
            parity=native_parity(A,m,n,fit['fractions']);parities.append(dict(sample=sid,atlas=name,**parity))
            for i,c in enumerate(cells):fractions.append(dict(library_id=sample['library_id'],sample=sid,domain=sample['domain'],atlas=name,cell_type=c,
                fraction=fit['fractions'][i],nnls_fraction=fit['nnls'][i],technical_minimum_met=enough,identifiable=identifiable))
            if name!=primary(sample):continue
            for setting,threshold,error in [('confidence_70',70,0.),('confidence_90',90,0.)]+[(f'error_{int(e*100):02}',80,e) for e in POLICY['sensitivity_error_rates']]:
                sm,sn=aggregate(z,len(markers),threshold);other=fit_counts(A,sm,sn,error=error)
                if other is None:continue
                for i,c in enumerate(cells):sensitivity.append(dict(sample=sid,atlas=name,setting=setting,cell_type=c,fraction=other['fractions'][i],
                    primary_fraction=fit['fractions'][i],absolute_change=abs(other['fractions'][i]-fit['fractions'][i])))
        write_json(ROOT/'cache'/sid/'fits.json',dict(sample=sid,policy=POLICY,models=allfits))
        print(sid,'fits complete',flush=True)
    write_tsv(ROOT/'source_data/fractions_all_models.tsv',fractions)
    write_tsv(ROOT/'source_data/model_qc.tsv',qc)
    write_tsv(ROOT/'source_data/parameter_sensitivity.tsv',sensitivity)
    write_tsv(ROOT/'source_data/nanomix_likelihood_parity.tsv',parities)
    write_json(ROOT/'provenance/fitting.json',dict(completed_at=now(),solver='Nanomix binomial likelihood; local analytic-gradient SLSQP with convergence checks',
        native_NNLS_baseline=True,native_likelihood_parity_max=max(r['absolute_difference'] for r in parities),
        script=stamp(__file__),model_code=stamp(ROOT/'scripts/model.py'),policy=POLICY,
        input_counts=[stamp(p) for p in (ROOT/'cache').glob('*/*.npz')]))
if __name__=='__main__':main()
