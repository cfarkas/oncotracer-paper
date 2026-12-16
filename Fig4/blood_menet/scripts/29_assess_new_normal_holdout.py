#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Evaluate fixed hybrid models on the newly held-out GSE166844 publication family."""
import argparse,collections,json,resource,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from retraining_common import module,load_npz,stamp,verify,write_json,write_tsv,now,FINE_PARENT
import nnls_refit_model as fits
import hybrid_methylation_models as models
RUN=module('24_compare_tape_nnls.py','hybrid_holdout_api')


def make_cases(ref,patient,stats,seed,repetitions):
    rng=np.random.default_rng(seed);classes=stats['classes'];loc={int(v):i for i,v in enumerate(ref['ix'])}
    columns=np.array([loc[int(v)] for v in stats['ix']]);B=ref['beta'][:,columns]
    n_native=patient['sites'][:,stats['ix']].astype(np.int32)
    xs=[];ys=[];ns=[];donors=[];samples=[]
    for sample_index,sample in enumerate(patient['samples']):
        for donor in sorted(set(ref['donors'])):
            ids=np.flatnonzero(ref['donors']==donor)
            if len(set(ref['broad'][ids]))!=len(ids):raise ValueError('Duplicate donor/lineage profile')
            available=np.array([classes.index(c) for c in ref['broad'][ids]])
            w=RUN.API.mixture_weights(rng,repetitions,available,len(classes))
            beta=np.zeros((repetitions,len(columns)),np.float32);known=np.ones_like(beta,bool)
            for index,k in zip(ids,available):
                beta+=w[:,k,None]*np.nan_to_num(B[index],nan=0)
                known&=np.isfinite(B[index])[None]|(w[:,k,None]==0)
            counts=np.broadcast_to(n_native[sample_index],beta.shape).copy();counts[~known]=0
            methylated=rng.binomial(counts,beta.clip(0,1))
            x=np.divide(methylated,counts,out=np.full(beta.shape,.5,np.float32),where=counts>0)
            xs.append(x);ys.append(w);ns.append(counts);donors.extend([str(donor)]*repetitions);samples.extend([str(sample)]*repetitions)
    x,y,n=np.concatenate(xs),np.concatenate(ys),np.concatenate(ns)
    samples,donors=np.array(samples),np.array(donors)
    cohort=np.empty(len(x),int)
    for sample in patient['samples']:
        ids=np.flatnonzero(samples==sample);cohort[ids]=rng.permutation(len(ids))
    return dict(x=x,y=y,n=n,donor=donors,sample=samples,replicate=cohort)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,default=RUN.DEFAULT)
    ap.add_argument('--device',default='cuda:0');ap.add_argument('--mixtures-per-donor',type=int,default=16)
    a=ap.parse_args();out=a.output/'new_normal_holdout'
    if (out/'assessment.json').exists():raise SystemExit('Holdout assessment is immutable.')
    start=time.monotonic();cpu_start=time.process_time()
    completion=json.loads((a.output/'completed.json').read_text());prepared=json.loads((out/'prepared.json').read_text());verify(prepared['output'])
    patient=load_npz(RUN.SOURCE/'inputs/patients.npz');ref=load_npz(out/'references.npz')
    torch.set_num_threads(4)
    if a.device.startswith('cuda'):torch.cuda.reset_peak_memory_stats()
    (out/'source_data').mkdir(exist_ok=True);(out/'figures').mkdir(exist_ok=True)
    config=argparse.Namespace(output=out,device=a.device,batch_size=64)
    final=json.loads((a.output/'provenance/final_models.json').read_text())
    recipes=pd.read_csv(RUN.NNLS/'source_data/final_recipes.tsv',sep='\t')
    summaries=[];rows=[];donor_rows=[];model_stamps=[]
    for task in ['broad','fine']:
        print('Evaluating newly held-out cohort:',task,flush=True)
        stats=load_npz(a.output/'models'/f'{task}_final_references.npz');stats['classes']=stats['classes'].tolist()
        broad_classes=sorted(set(FINE_PARENT[c] for c in stats['classes'])) if task=='fine' else stats['classes']
        generation_stats=dict(stats,classes=broad_classes)
        cases=make_cases(ref,patient,generation_stats,20261124,a.mixtures_per_donor)
        print('Matched observations:',len(cases['x']),flush=True)
        recipe=recipes[recipes.task==task].iloc[0].recipe
        predictions={'tuned_NNLS':(RUN.nnls_predictions(cases,stats,recipe),None)}
        for kind in ['TAPE','neural_weighting']:
            print('Predicting',task,kind,flush=True)
            folder=a.output/'models'/f'{task}_final_{kind}';receipt=json.loads((folder/'training.json').read_text());verify(receipt['weights'])
            model=RUN.build_model(kind,stats,a.device)
            model.load_state_dict(torch.load(folder/'weights.pt',map_location=a.device,weights_only=True))
            model_stamps.append(stamp(folder/'weights.pt'))
            if kind=='TAPE':
                steps=next(r['adaptation_steps'] for r in final if r['task']==task and r['kind']=='TAPE')
                predictions['TAPE_frozen']=RUN.raw_predict(model,cases,stats,config)
                # Adapter allocates output width using y; use model-space placeholder labels only.
                adapt_cases=dict(cases,y=np.zeros((len(cases['x']),len(stats['classes'])),np.float32))
                predictions['TAPE_adapted']=(RUN.adapted_prediction(model,adapt_cases,stats,steps,config,f'new_holdout_{task}'),None)
            else:
                predictions['neural_weighting_NNLS']=RUN.raw_predict(model,cases,stats,config)
                predictions['static_weighted_QP']=RUN.raw_predict(model,cases,stats,config,False)
            del model
            if a.device.startswith('cuda'):torch.cuda.empty_cache()
        projection=np.zeros((len(stats['classes']),len(broad_classes)))
        for i,label in enumerate(stats['classes']):projection[i,broad_classes.index(FINE_PARENT[label] if task=='fine' else label)]=1
        for method,(original,residual) in predictions.items():
            pred=original@projection
            valid=np.isfinite(pred).all(1)&((cases['n']>0).sum(1)>=50)&(cases['n'].sum(1)>=100)
            if residual is not None:valid&=np.isfinite(residual)&(residual<=2e-5)
            error=np.where(valid,np.abs(pred-cases['y']).sum(1)/2,1.)
            pure=cases['y'].max(1)>.99999
            correct=valid&(pred.argmax(1)==cases['y'].argmax(1))
            absent=(cases['y']==0)&valid[:,None]
            fpr=float((pred[absent]>.05).mean()) if absent.any() else None
            summaries.append(dict(model_resolution=task,evaluated_resolution='broad',method=method,attempts=len(pred),
                evaluable=int(valid.sum()),median_TV=float(np.median(error)),mean_TV=float(error.mean()),p90_TV=float(np.quantile(error,.9)),
                absent_state_false_positive_rate=fpr,pure_cases=int(pure.sum()),pure_dominant_lineage_agreement=float(correct[pure].mean()),
                individual_identifiers=len(set(cases['donor'])),publication_families=1,fine_subtype_truth_available=False))
            for donor in sorted(set(cases['donor'])):
                ix=cases['donor']==donor
                donor_rows.append(dict(model_resolution=task,method=method,donor=donor,attempts=int(ix.sum()),mean_TV=float(error[ix].mean()),median_TV=float(np.median(error[ix]))))
            for j in range(len(pred)):
                record=dict(model_resolution=task,method=method,donor=str(cases['donor'][j]),coverage_sample=str(cases['sample'][j]),
                            cohort=int(cases['replicate'][j]),total_variation=float(error[j]),evaluable=bool(valid[j]))
                for k,label in enumerate(broad_classes):
                    record['true_'+label]=float(cases['y'][j,k]);record['predicted_'+label]=float(pred[j,k]) if np.isfinite(pred[j,k]) else None
                rows.append(record)
        np.savez_compressed(out/'source_data'/f'{task}_heldout_observations.npz',**cases)
    write_tsv(out/'source_data/method_comparison.tsv',summaries)
    write_tsv(out/'source_data/heldout_predictions.tsv',rows)
    write_tsv(out/'source_data/individual_comparison.tsv',donor_rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'pdf.fonttype':42})
    methods=RUN.METHODS;names=['Tuned NNLS','Static weights + QP','TAPE before adaptation','TAPE adapted','Neural weights + NNLS']
    colors=['#2876A8','#62A5B4','#E69F00','#D55E00','#8064A2']
    fig,axs=plt.subplots(1,2,figsize=(15,6),layout='constrained')
    for ax,task in zip(axs,['broad','fine']):
        for i,(method,color) in enumerate(zip(methods,colors)):
            row=next(r for r in summaries if r['model_resolution']==task and r['method']==method);value=row['median_TV']*100
            ax.barh(i,value,color=color);ax.text(value+1,i,f'{value:.1f}',va='center',fontweight='bold',color='black')
        ax.set_yticks(range(5),names);ax.invert_yaxis();ax.set_xlim(0,105);ax.set_xlabel('Median broad-mixture error (pp)')
        ax.set_title('Broad models' if task=='broad' else 'Fine models aggregated to broad lineages',fontweight='bold',fontsize=16)
        ax.spines[['top','right']].set_visible(False)
    fig.savefig(out/'figures/new_normal_holdout.pdf');fig.savefig(out/'figures/new_normal_holdout.png',dpi=180);plt.close(fig)
    note=('New held-out GSE166844 publication family: 141 sorted profiles, 29 retained individual identifiers from a monozygotic-twin cohort.\n'
          'GSE103541 is related and shares 136 array IDs; it was excluded from this test. No publication/GSM/array-ID overlap was detected with the seven fitting studies.\n'
          'Five broad cell classes have ground truth. Fine-model predictions are aggregated to those broad parent labels; no fine-subtype validation is claimed.\n'
          'Reference profiles are combined into synthetic mixtures and sampled at native coverage. These are not native ONT validation samples or measured patient cell fractions.\n'
          'Each TAPE adaptation cohort is unlabeled and contains one of each native coverage mask. No external labels select epochs, adaptation budgets or checkpoints.\n'
          'Individuals include twins, so no p value or confidence interval treats the 29 identifiers or synthetic mixtures as independent donors.\n')
    (out/'assessment_summary.txt').write_text(note+'\n'+pd.DataFrame(summaries).to_string(index=False)+'\n')
    write_json(out/'assessment.json',dict(completed_at=now(),training_completion=stamp(a.output/'completed.json'),
        preparation=stamp(out/'prepared.json'),script=stamp(__file__),models=model_stamps,seed=20261124,
        mixtures_per_donor_per_coverage_mask=a.mixtures_per_donor,heldout_labels_used_for_tuning=False,
        tested_resolution='Five broad lineages only; fine predictions aggregated',clinical_accuracy_validated=False,
        reference_signatures=[stamp(a.output/'models'/f'{task}_final_references.npz') for task in ['broad','fine']],
        final_model_selection=stamp(a.output/'provenance/final_models.json'),
        resources=dict(CPU_threads=4,GPU=torch.cuda.get_device_name() if a.device.startswith('cuda') else None,
            elapsed_seconds=time.monotonic()-start,cpu_seconds=time.process_time()-cpu_start,
            peak_RSS_GiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2,
            peak_GPU_allocated_GiB=torch.cuda.max_memory_allocated()/1024**3 if a.device.startswith('cuda') else 0),
        outputs=[stamp(p) for d in ['source_data','figures'] for p in sorted((out/d).glob('*'))]))
    print(pd.DataFrame(summaries).to_string(index=False))

if __name__=='__main__':main()
