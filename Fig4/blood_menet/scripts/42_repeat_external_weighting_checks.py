#!/usr/bin/env python3
"""Repeated external checks with frozen observations; no external model selection."""
import argparse,json,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from retraining_common import *
import hybrid_methylation_models as models
RUN=module('24_compare_tape_nnls.py','external_weighting_api')
OLD=ROOT/'blood_menet/hybrid_20261124'
CORR=ROOT/'blood_menet/reference_correction_20261124'
DEFAULT=ROOT/'blood_menet/retrained_20261125'

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,default=DEFAULT)
    ap.add_argument('--device',default='cuda:0');a=ap.parse_args();out=a.output.resolve()
    if (out/'provenance/repeated_external_checks.json').exists():raise SystemExit('Completed external assessment is immutable')
    torch.set_num_threads(4);start=time.monotonic();summaries=[];rows=[];donors=[];inputs=[]
    configurations=[('GSE166844','broad',OLD/'new_normal_holdout/source_data/broad_heldout_observations.npz'),
                    ('GSE166844','fine',OLD/'new_normal_holdout/source_data/fine_heldout_observations.npz'),
                    ('GSE68456','broad',CORR/'erythroid_challenge/observations.npz')]
    adult=json.loads((OLD/'new_normal_holdout/assessment.json').read_text())
    neonatal=json.loads((CORR/'erythroid_challenge/assessment.json').read_text())
    inputs.extend([stamp(OLD/'new_normal_holdout/assessment.json'),stamp(CORR/'erythroid_challenge/assessment.json')])
    for study,task,cache in configurations:
        if not (out/f'completed_{task}.json').is_file():raise ValueError('Fit unfinished')
        # Epochs and recipe were selected using original inner validation only.
        decision=json.loads((out/'provenance'/f'{task}_final_selection.json').read_text())
        recipe=decision['selected_recipe'];folder=out/'models'/f'{task}_final_{recipe}'
        receipt=json.loads((folder/'training.json').read_text());verify(receipt['weights'])
        pinned=next(item for item in adult['outputs'] if item['path']==str(cache.resolve())) if study=='GSE166844' else neonatal['observations']
        verify(pinned);inputs.extend([stamp(cache),stamp(folder/'training.json'),stamp(out/'provenance'/f'{task}_final_selection.json')])
        data=load_npz(cache);original=load_npz(OLD/'models'/f'{task}_final_references.npz')
        stats=load_npz(out/'models'/f'{task}_final_references.npz');stats['classes']=stats['classes'].tolist()
        if stats['classes']!=original['classes'].tolist():raise ValueError('Taxonomy differs')
        lookup={int(v):i for i,v in enumerate(original['ix'])}
        if not set(stats['ix']).issubset(lookup):raise ValueError('New markers lack frozen observations')
        columns=[lookup[int(v)] for v in stats['ix']]
        for key in ['x','n']:data[key]=data[key][:,columns]
        model=RUN.build_model('neural_weighting',stats,a.device)
        model.load_state_dict(torch.load(folder/'weights.pt',map_location=a.device,weights_only=True))
        raw,res=RUN.raw_predict(model,data,stats,argparse.Namespace(device=a.device,batch_size=64))
        broad=sorted(set(FINE_PARENT[c] for c in stats['classes'])) if task=='fine' else stats['classes']
        projection=np.array([[float((FINE_PARENT[c] if task=='fine' else c)==b) for b in broad] for c in stats['classes']])
        predicted=raw@projection
        if predicted.shape!=data['y'].shape:raise ValueError('External truth dimensions differ')
        enough=((data['n']>0).sum(1)>=50)&(data['n'].sum(1)>=100)
        valid=enough&np.isfinite(predicted).all(1)&np.isfinite(res)&(res<=2e-5)
        error=np.where(valid,.5*np.abs(predicted-data['y']).sum(1),1.)
        for j in range(len(error)):
            row=dict(study=study,model_resolution=task,method=recipe,donor=str(data['donor'][j]),
                coverage_sample=str(data['sample'][j]),cohort=int(data['replicate'][j]),evaluable=bool(valid[j]),total_variation=float(error[j]))
            for k,label in enumerate(broad):row['true_'+label]=float(data['y'][j,k]);row['predicted_'+label]=float(predicted[j,k])
            rows.append(row)
        current=pd.DataFrame(rows);current=current[(current.study==study)&(current.model_resolution==task)]
        if study=='GSE166844':
            baseline=pd.read_csv(OLD/'new_normal_holdout/source_data/heldout_predictions.tsv',sep='\t')
            baseline=baseline[(baseline.model_resolution==task)&(baseline.method=='neural_weighting_NNLS')].copy()
        else:
            baseline=pd.read_csv(CORR/'erythroid_challenge/predictions.tsv',sep='\t')
            baseline=baseline[baseline.method=='neural_weighting_NNLS'].copy().rename(columns={'sample':'coverage_sample','replicate':'cohort'})
            baseline['model_resolution']=task
        baseline['study']=study
        keys=['donor','coverage_sample','cohort']
        pair=current.merge(baseline,on=keys,validate='one_to_one',suffixes=('_new','_old'))
        if len(pair)!=len(current) or len(pair)!=len(baseline):raise ValueError('External denominator changed')
        for label in broad:
            if not np.allclose(pair['true_'+label+'_new'],pair['true_'+label+'_old'],atol=1e-12,rtol=1e-12):raise ValueError('External truths changed')
        for method,g in [(recipe,current),('neural_weighting_NNLS',baseline)]:
            ev=g.evaluable.to_numpy(bool);pred=g[['predicted_'+b for b in broad]].to_numpy();y=g[['true_'+b for b in broad]].to_numpy()
            pure=y.max(1)>.99999;absent=(y==0)&ev[:,None]
            er=broad.index('Erythroid progenitor');eneg=ev&(y[:,er]==0);epos=ev&(y[:,er]>=.10)
            summaries.append(dict(study=study,model_resolution=task,evaluated_resolution='broad',method=method,
                attempts=len(g),evaluable=int(ev.sum()),median_TV_pp=float(g.total_variation.median()*100),mean_TV_pp=float(g.total_variation.mean()*100),
                p90_TV_pp=float(g.total_variation.quantile(.9)*100),absent_state_false_positive_rate=float((pred[absent]>.05).mean()),
                pure_dominant_agreement=float(((pred.argmax(1)==y.argmax(1))&ev)[pure].mean()),
                erythroid_false_positive_rate_5pct=float((pred[eneg,er]>.05).mean()) if eneg.any() else None,
                erythroid_sensitivity_true_ge_10pct=float((pred[epos,er]>.05).mean()) if epos.any() else None,
                erythroid_positive_attempts=int(epos.sum()),recorded_individuals=g.donor.nunique(),
                independent_new_validation=False,fine_subtype_truth_available=False))
        for donor,h in pair.groupby('donor'):
            donors.append(dict(study=study,model_resolution=task,method=recipe,donor=donor,attempts=len(h),
                mean_error_reduction_pp=float(100*(h.total_variation_old-h.total_variation_new).mean())))
        del model
        if a.device.startswith('cuda'):torch.cuda.empty_cache()
    pd.DataFrame(rows).to_csv(out/'source_data/repeated_external_predictions.csv',index=False)
    summary=pd.DataFrame(summaries);summary.to_csv(out/'source_data/repeated_external_comparison.csv',index=False)
    pd.DataFrame(donors).to_csv(out/'source_data/repeated_external_individual_changes.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'pdf.fonttype':42})
    fig,axs=plt.subplots(1,3,figsize=(14,4.8),layout='constrained')
    for ax,(study,task,_) in zip(axs,configurations):
        g=summary[(summary.study==study)&(summary.model_resolution==task)]
        for j,r in enumerate(g.itertuples()):
            ax.bar(j,r.median_TV_pp,color='#2C8A76' if r.method!='neural_weighting_NNLS' else '#2876A8')
            ax.text(j,r.median_TV_pp+1,f'{r.median_TV_pp:.1f}',ha='center',fontweight='bold')
        ax.set_xticks([0,1],['New inner-selected','Previous best'],rotation=25,ha='right');ax.set_ylim(0,max(50,float(g.median_TV_pp.max())+10))
        ax.set_ylabel('Median mixture error (pp)');ax.set_title(f'{study}\n{task} model → broad truth',fontweight='bold',fontsize=15);ax.spines[['top','right']].set_visible(False)
    fig.savefig(out/'figures/Repeated_external_checks.pdf');fig.savefig(out/'figures/Repeated_external_checks.png',dpi=170);plt.close(fig)
    write_json(out/'provenance/repeated_external_checks.json',dict(completed_at=now(),script=stamp(__file__),inputs=inputs,
        elapsed_seconds=time.monotonic()-start,CPU_threads=4,GPU=a.device,independent_new_validation=False,
        fine_subtype_truth_available=False,external_labels_used_for_fitting_or_selection=False,
        caveat='Previously examined normal-reference cohorts; neonatal nRBC is a domain-shift challenge, not adult erythroid stage truth. No native ONT mixture proportions are known.',
        outputs=[stamp(out/'source_data'/n) for n in ['repeated_external_comparison.csv','repeated_external_predictions.csv','repeated_external_individual_changes.csv']]+[stamp(out/'figures/Repeated_external_checks.pdf')]))
    print(summary.to_string(index=False))

if __name__=='__main__':main()
