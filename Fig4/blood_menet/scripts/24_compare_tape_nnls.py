#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Matched, isolated TAPE-methylation and neural-weighted NNLS experiment."""
from __future__ import annotations
import argparse, copy, csv, fcntl, gc, json, os, resource, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from retraining_common import *
import nnls_refit_model as fits
import hybrid_methylation_models as models

SOURCE=ROOT/'blood_menet/retrained_20261123'
NNLS=ROOT/'blood_menet/nnls_refit_20261123'
DEFAULT=ROOT/'blood_menet/hybrid_20261124'
API=module('11_train_refined_models.py','hybrid_frozen_api')
TRAINING=module('16_train_coverage_robust.py','hybrid_training_api')
METHODS=['tuned_NNLS','static_weighted_QP','TAPE_frozen','TAPE_adapted','neural_weighting_NNLS']


def state(args,stage,**kwargs):
    write_json(args.output/'status.json',dict(updated_at=now(),pid=os.getpid(),stage=stage,**kwargs))


def partition(ref,task,fold,seed):
    labels=ref[task];classes=sorted(set(labels[(ref['role']=='train')&(labels!='')]))
    outer,test=API.groups_for(ref,labels,fold)
    folder=SOURCE/'models'/f'{task}_coverage_flat_fold{fold}_seed{seed}'
    receipt=json.loads((folder/'training.json').read_text());verify(receipt['feature_file'])
    feature=load_npz(folder/'features.npz')
    if feature['classes'].tolist()!=classes:raise ValueError('Taxonomy changed')
    train=outer[np.isin(ref['group'][outer],receipt['inputs']['train_groups'])]
    inner=outer[np.isin(ref['group'][outer],receipt['inputs']['validation_groups'])]
    sets=[set(ref['group'][z]) for z in [train,inner,test]]
    if any(sets[i]&sets[j] for i,j in [(0,1),(0,2),(1,2)]):raise ValueError('Donor/study leakage')
    if len(train)+len(inner)!=len(outer):raise ValueError('Incomplete frozen partition')
    return dict(classes=classes,labels=labels,outer=outer,test=test,train=train,inner=inner,
                ix=feature['ix'],source_receipt=stamp(folder/'training.json'))


def stats_for(ref,part,ids):
    stats=fits.reference_statistics(ref,part['labels'],part['classes'],ids,part['ix'])
    supported=stats['supported']; valid=np.isfinite(stats['A'][:,supported]).all(1)
    if not valid.all():raise ValueError('Frozen feature lacks complete supported signatures')
    return stats


def feature_spec(part,stats):
    return dict(ix=part['ix'],imputation=np.mean(stats['A'][:,stats['supported']],axis=1).astype(np.float32))


def simulated(ref,patient,part,stats,ids,seed,mixtures):
    sim=API.Simulator(ref,patient,part['labels'],part['classes'],ids,feature_spec(part,stats),seed,'cpu',False)
    xs,ys,ns=[],[],[]
    for i,sid in enumerate(patient['samples']):
        x,y,n=[v.cpu().numpy() for v in sim.draw(mixtures,i)]
        xs.append(x);ys.append(y);ns.append(n)
    return dict(x=np.concatenate(xs),y=np.concatenate(ys),n=np.concatenate(ns),
                sample=np.repeat(patient['samples'],mixtures),replicate=np.tile(np.arange(mixtures),len(patient['samples'])))


def eligibility(data,stats):
    enough=((data['n']>0).sum(1)>=50)&(data['n'].sum(1)>=100)
    represented=~np.any((data['y']>0)&~stats['supported'][None],1)
    return enough,represented


def total_errors(pred,data,stats,residual=None):
    enough,represented=eligibility(data,stats)
    finite=np.isfinite(pred).all(1)
    if residual is not None:finite&=np.isfinite(residual)&(residual<=2e-5)
    valid=enough&represented&finite
    errors=np.where(valid,np.abs(pred-data['y']).sum(1)/2,1.)
    reason=np.where(~represented,'heldout_class_missing_in_training',
           np.where(~enough,'insufficient_observed_evidence',np.where(~finite,'numerical_failure','')))
    return errors,valid,reason


def build_model(kind,stats,device):
    support=stats['supported'];A=stats['A'][:,support]
    if kind=='TAPE':model=models.MethylationTAPE(A)
    else:model=models.NeuralWeightedNNLS(A,stats['variance'],stats['studies_per_marker'][:,support])
    return model.to(device)


def expand(pred,stats):
    out=np.zeros((len(pred),len(stats['supported'])),np.float32)
    out[:,stats['supported']]=pred
    return out


def raw_predict(model,data,stats,args,learned=True):
    p,res=models.predict(model,data['x'],data['n'],args.device,args.batch_size,learned)
    return expand(p,stats),res


def fit_model(ref,patient,part,stats,ids,validation,kind,tag,seed,args,epochs=None):
    folder=args.output/'models'/tag;folder.mkdir(parents=True,exist_ok=True)
    identity=dict(run=args.identity,kind=kind,seed=seed,epochs=epochs,groups=sorted(set(ref['group'][ids])),
                  reference_sha256=args.reference_sha,
                  features=part['ix'].tolist())
    receipt_path=folder/'training.json'
    if receipt_path.exists():
        receipt=json.loads(receipt_path.read_text())
        if receipt['identity']!=identity:raise ValueError('Completed model identity differs: '+tag)
        verify(receipt['weights']);model=build_model(kind,stats,args.device)
        model.load_state_dict(torch.load(folder/'weights.pt',map_location=args.device,weights_only=True))
        return model,receipt
    torch.manual_seed(seed);model=build_model(kind,stats,args.device)
    optimizer=torch.optim.Adam(model.parameters(),lr=1e-4 if kind=='TAPE' else 1e-3)
    sim=TRAINING.CoverageRobustSimulator(ref,patient,part['labels'],part['classes'],ids,feature_spec(part,stats),seed,args.device,True)
    target_epochs=epochs or args.epochs; best=float('inf');best_state=None;best_epoch=0;history=[];start=time.monotonic();bad=0
    for epoch in range(1,target_epochs+1):
        model.train();losses=[];attempts=accepted=updates=0
        for update in range(args.steps_per_epoch):
            x,y,n=sim.draw(args.batch_size);attempts+=len(x)
            keep=((n>0).sum(1)>=50)&(n.sum(1)>=100)
            if not bool(keep.any()):continue
            x,y,n=x[keep],y[keep][:,stats['supported']],n[keep];accepted+=len(x)
            optimizer.zero_grad(set_to_none=True)
            if kind=='TAPE':
                recon,pred,sig=model(x,n)
                loss=F.l1_loss(pred,y)+models.reconstruction_loss(recon,x,n)
            else:
                pred,w,mult=model(x,n)
                if not torch.isfinite(pred).all():raise ValueError('Nonfinite training QP')
                loss=F.l1_loss(pred,y)+.001*mult.log().square().mean()
            if not torch.isfinite(loss):raise ValueError('Nonfinite training objective')
            loss.backward()
            gradient_norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5)
            if not torch.isfinite(gradient_norm):raise ValueError('Nonfinite training gradient')
            optimizer.step()
            losses.append(float(loss.detach()));updates+=1
        if not updates:raise ValueError('No eligible training mixtures')
        score=None
        if validation is not None:
            p,res=raw_predict(model,validation,stats,args)
            err,_,_=total_errors(p,validation,stats,res);score=float(err.mean())
            if score<best-1e-5:
                best=score;best_epoch=epoch;bad=0
                best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            else:bad+=1
        else:best_epoch=epoch
        history.append(dict(model=tag,kind=kind,epoch=epoch,training_loss=float(np.mean(losses)),
                            validation_mean_TV=score,attempted_mixtures=attempts,accepted_mixtures=accepted,
                            optimizer_updates=updates,elapsed_seconds=time.monotonic()-start))
        write_tsv(folder/'epochs.tsv',history)
        state(args,'training',model=tag,epoch=epoch,max_epochs=target_epochs,validation_mean_TV=score)
        print(tag,'epoch',epoch,'loss',round(history[-1]['training_loss'],5),'val',score,flush=True)
        if validation is not None and epoch>=args.minimum_epochs and bad>=args.patience:break
    if best_state is not None:model.load_state_dict(best_state)
    model.eval();torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},folder/'weights.pt')
    receipt=dict(identity=identity,completed_at=now(),best_epoch=best_epoch,epochs_run=len(history),
                 best_validation_mean_TV=None if validation is None else best,weights=stamp(folder/'weights.pt'),
                 history=stamp(folder/'epochs.tsv'),elapsed_seconds=time.monotonic()-start,
                 trained_profiles=len(ids),trained_groups=sorted(set(ref['group'][ids])))
    write_json(receipt_path,receipt);del sim;gc.collect()
    return model,receipt


def adapted_prediction(model,data,stats,steps,args,tag):
    # Each synthetic cohort contains exactly one observation for each of 12 coverage masks.
    base={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    out=np.full_like(data['y'],np.nan,dtype=np.float32);hist=[]
    for replicate in np.unique(data['replicate']):
        ids=np.flatnonzero(data['replicate']==replicate)
        model.load_state_dict(base)
        p,loss=models.adapt_tape(model,data['x'][ids],data['n'][ids],args.device,steps,20261124+int(replicate))
        out[ids]=expand(p,stats)
        if loss:hist.append(dict(cohort=int(replicate),cohort_size=len(ids),steps_per_stage=steps,
                    initial_reconstruction=loss[0]['reconstruction'],final_reconstruction=loss[-1]['reconstruction']))
    model.load_state_dict(base);model.eval()
    if hist:write_tsv(args.output/'source_data'/f'adaptation_{tag}.tsv',hist)
    return out


def nnls_predictions(data,stats,recipe):
    predictions=[]
    for x,n in zip(data['x'],data['n']):
        p,_,_=fits.fit(stats,x,n,recipe)
        predictions.append(p if p is not None else np.full(len(stats['supported']),np.nan))
    return np.asarray(predictions)


def record_predictions(rows,cells,task,fold,method,pred,data,stats,residual=None):
    error,valid,reason=total_errors(pred,data,stats,residual)
    for j in range(len(pred)):
        key=dict(task=task,fold=fold,coverage_sample=str(data['sample'][j]),replicate=int(data['replicate'][j]),method=method)
        rows.append(dict(**key,total_variation=float(error[j]),evaluable=bool(valid[j]),reason=str(reason[j]),
                         observed_regions=int((data['n'][j]>0).sum()),observed_CpGs=int(data['n'][j].sum()),
                         kkt_residual=None if residual is None else float(residual[j])))
        for k,label in enumerate(stats['classes']):
            cells.append(dict(**key,cell_type=label,true_fraction=float(data['y'][j,k]),
                      predicted_fraction=float(pred[j,k]) if np.isfinite(pred[j,k]) else None,evaluable=bool(valid[j])))


def run_crossvalidation(ref,patient,args):
    rows=[];cells=[];selection=[];receipts=[]
    recipes=pd.read_csv(NNLS/'source_data/selected_recipes.tsv',sep='\t')
    for task in args.tasks:
        for fold in args.folds:
            part=partition(ref,task,fold,20261122+fold)
            inner_stats=stats_for(ref,part,part['train']);full=stats_for(ref,part,part['outer'])
            inner_stats['classes']=full['classes']=part['classes']
            val=simulated(ref,patient,part,inner_stats,part['inner'],20261124+1000+fold,args.inner_mixtures)
            test=simulated(ref,patient,part,full,part['test'],20261124+900000+fold,args.mixtures)
            # Immutable matched observations: neural models and NNLS consume identical arrays.
            cache=args.output/'inputs'/f'{task}_fold{fold}_evaluation.npz';np.savez_compressed(cache,**test)
            write_json(cache.with_suffix('.json'),dict(sha256=sha(cache),source=part['source_receipt'],
                 fitting_groups=sorted(set(ref['group'][part['train']])),validation_groups=sorted(set(ref['group'][part['inner']])),
                 refit_groups=sorted(set(ref['group'][part['outer']])),test_groups=sorted(set(ref['group'][part['test']])),
                 no_patient_diagnoses=True,outer_folds_previously_inspected=True))
            state(args,'TAPE_inner',task=task,fold=fold)
            tape_inner,tape_receipt=fit_model(ref,patient,part,inner_stats,part['train'],val,'TAPE',f'{task}_fold{fold}_TAPE_inner',20261124+fold,args)
            scores=[]
            for steps in args.adaptation_grid:
                pred=adapted_prediction(tape_inner,val,inner_stats,steps,args,f'{task}_fold{fold}_inner_steps{steps}')
                err,_,_=total_errors(pred,val,inner_stats)
                scores.append(dict(task=task,fold=fold,steps_per_stage=steps,mean_TV=float(err.mean())))
            selected=min(scores,key=lambda r:(r['mean_TV'],r['steps_per_stage']))
            for r in scores:r['selected']=r is selected
            selection.extend(scores)
            del tape_inner;gc.collect();torch.cuda.empty_cache() if args.device.startswith('cuda') else None
            tape,outer_receipt=fit_model(ref,patient,part,full,part['outer'],None,'TAPE',f'{task}_fold{fold}_TAPE_refit',20261124+fold,args,tape_receipt['best_epoch'])
            frozen,res=raw_predict(tape,test,full,args)
            adapted=adapted_prediction(tape,test,full,selected['steps_per_stage'],args,f'{task}_fold{fold}_outer')
            record_predictions(rows,cells,task,fold,'TAPE_frozen',frozen,test,full)
            record_predictions(rows,cells,task,fold,'TAPE_adapted',adapted,test,full)
            del tape;gc.collect();torch.cuda.empty_cache() if args.device.startswith('cuda') else None
            # Train weighting only after TAPE has been fitted and assessed for this fold.
            neural_inner,neural_receipt=fit_model(ref,patient,part,inner_stats,part['train'],val,'neural_weighting',f'{task}_fold{fold}_neural_inner',20261124+fold,args)
            del neural_inner;gc.collect();torch.cuda.empty_cache() if args.device.startswith('cuda') else None
            neural,neural_refit=fit_model(ref,patient,part,full,part['outer'],None,'neural_weighting',f'{task}_fold{fold}_neural_refit',20261124+fold,args,neural_receipt['best_epoch'])
            pred,res=raw_predict(neural,test,full,args)
            record_predictions(rows,cells,task,fold,'neural_weighting_NNLS',pred,test,full,res)
            static,static_res=raw_predict(neural,test,full,args,False)
            record_predictions(rows,cells,task,fold,'static_weighted_QP',static,test,full,static_res)
            recipe=recipes[(recipes.task==task)&(recipes.fold==fold)].iloc[0].recipe
            baseline=nnls_predictions(test,full,recipe)
            record_predictions(rows,cells,task,fold,'tuned_NNLS',baseline,test,full)
            receipts.append(dict(task=task,fold=fold,tape_epochs=tape_receipt['best_epoch'],
                                 neural_epochs=neural_receipt['best_epoch'],adaptation_steps=selected['steps_per_stage'],recipe=recipe))
            np.savez_compressed(args.output/'models'/f'{task}_fold{fold}_references.npz',**{k:v for k,v in full.items() if k!='classes'},ix=part['ix'],classes=part['classes'])
            write_tsv(args.output/'source_data/heldout_mixtures.tsv',rows)
            write_tsv(args.output/'source_data/heldout_cell_types.tsv',cells)
            write_tsv(args.output/'source_data/adaptation_selection.tsv',selection)
            write_tsv(args.output/'source_data/selected_training.tsv',receipts)
            del neural;gc.collect();torch.cuda.empty_cache() if args.device.startswith('cuda') else None
            print('Completed matched fold',task,fold,flush=True)
    return rows,cells,selection,receipts


def final_predictions(ref,patient,selections,training,args):
    clinical=[];external=[];external_cells=[];receipts=[]
    recipes=pd.read_csv(NNLS/'source_data/final_recipes.tsv',sep='\t')
    selection=pd.DataFrame(selections)
    for task in args.tasks:
        part=partition(ref,task,-1,20261222)
        stats=stats_for(ref,part,part['outer']);stats['classes']=part['classes']
        supported=stats['supported'];ix=part['ix']
        actual=dict(x=patient['X'][:,ix].copy(),n=patient['sites'][:,ix].astype(np.float32),
                    y=np.zeros((len(patient['samples']),len(part['classes'])),np.float32),
                    sample=patient['samples'],replicate=np.zeros(len(patient['samples']),int))
        actual['x']=np.where(actual['n']>0,actual['x'],feature_spec(part,stats)['imputation'])
        recipe=recipes[recipes.task==task].iloc[0].recipe
        predictions={'tuned_NNLS':(nnls_predictions(actual,stats,recipe),None)}
        adaptation=selection[selection.task==task].groupby('steps_per_stage').mean_TV.mean()
        adapt_steps=int(adaptation.idxmin())
        # New final fits use all admitted training profiles, with budgets chosen internally.
        budgets={kind:max(1,int(np.median([r[key] for r in training if r['task']==task])))
                 for kind,key in [('TAPE','tape_epochs'),('neural_weighting','neural_epochs')]}
        extids=np.flatnonzero((ref['role']=='external_sorted_test')&np.isin(ref[task],part['classes']))
        ex=None
        if len(extids):
            rng=np.random.default_rng(20261124)
            xx=[];yy=[];nn=[];samples=[];profile_ids=[]
            for index in extids:
                beta=ref['beta'][index,ix];known=np.isfinite(beta)
                for pindex,sid in enumerate(patient['samples']):
                    n=patient['sites'][pindex,ix].copy().astype(np.int32);n[~known]=0
                    m=rng.binomial(n,np.nan_to_num(beta,nan=.5).clip(0,1))
                    x=np.divide(m,n,out=feature_spec(part,stats)['imputation'].copy(),where=n>0)
                    y=np.zeros(len(part['classes']),np.float32);y[part['classes'].index(ref[task][index])]=1
                    xx.append(x);yy.append(y);nn.append(n);samples.append(str(sid));profile_ids.append(int(index))
            order=rng.permutation(len(xx))
            ex=dict(x=np.array(xx)[order],y=np.array(yy)[order],n=np.array(nn)[order],
                    sample=np.array(samples)[order],profile=np.array(profile_ids)[order],
                    replicate=np.arange(len(xx))//len(patient['samples']))
        for kind in ['TAPE','neural_weighting']:
            model,receipt=fit_model(ref,patient,part,stats,part['outer'],None,kind,f'{task}_final_{kind}',20261224,args,budgets[kind])
            receipts.append(dict(task=task,kind=kind,epochs=budgets[kind],adaptation_steps=adapt_steps,
                                 training=stamp(args.output/'models'/f'{task}_final_{kind}'/'training.json')))
            if kind=='TAPE':
                predictions['TAPE_frozen']=raw_predict(model,actual,stats,args)
                predictions['TAPE_adapted']=(adapted_prediction(model,actual,stats,adapt_steps,args,f'{task}_clinical'),None)
                if ex is not None:
                    ep={'TAPE_frozen':raw_predict(model,ex,stats,args),
                        'TAPE_adapted':(adapted_prediction(model,ex,stats,adapt_steps,args,f'{task}_external'),None)}
            else:
                predictions['neural_weighting_NNLS']=raw_predict(model,actual,stats,args)
                predictions['static_weighted_QP']=raw_predict(model,actual,stats,args,False)
                if ex is not None:
                    ep={'neural_weighting_NNLS':raw_predict(model,ex,stats,args),
                        'static_weighted_QP':raw_predict(model,ex,stats,args,False),
                        'tuned_NNLS':(nnls_predictions(ex,stats,recipe),None)}
            if ex is not None:
                for method,(pred,res) in ep.items():
                    errs,valid,reason=total_errors(pred,ex,stats,res)
                    for j in range(len(pred)):
                        index=int(ex['profile'][j]);truth=part['classes'][int(ex['y'][j].argmax())]
                        external.append(dict(task=task,method=method,reference_index=index,
                            reference_group=str(ref['group'][index]),study=str(ref['study'][index]),
                            coverage_sample=str(ex['sample'][j]),true_class=truth,
                            predicted_class=part['classes'][int(pred[j].argmax())] if valid[j] else 'Not assessable',
                            total_variation=float(errs[j]),evaluable=bool(valid[j]),reason=str(reason[j])))
            del model;gc.collect();torch.cuda.empty_cache() if args.device.startswith('cuda') else None
        for method,(pred,res) in predictions.items():
            _,valid,reason=total_errors(pred,actual,stats,res)
            for i,sid in enumerate(patient['samples']):
                for k,label in enumerate(part['classes']):
                    clinical.append(dict(sample=str(sid),task=task,method=method,cell_type=label,
                         fraction=float(pred[i,k]) if valid[i] else None,assessable=bool(valid[i]),
                         observed_regions=int((actual['n'][i]>0).sum()),observed_CpGs=int(actual['n'][i].sum()),
                         status='exploratory_normal_reference_allocation' if valid[i] else str(reason[i]),
                         clinical_cell_fraction_validated=False))
        np.savez_compressed(args.output/'models'/f'{task}_final_references.npz',**{k:v for k,v in stats.items() if k!='classes'},ix=ix,classes=part['classes'])
        write_tsv(args.output/'source_data/patient_projections.tsv',clinical)
        if external:write_tsv(args.output/'source_data/external_sorted_simulations.tsv',external)
    write_json(args.output/'provenance/final_models.json',receipts)


def summarize(rows,cells,args):
    df=pd.DataFrame(rows);cell=pd.DataFrame(cells);summary=[];support=[];paired=[];folds=[]
    for (task,method),g in df.groupby(['task','method']):
        summary.append(dict(task=task,method=method,attempts=len(g),evaluable=int(g.evaluable.sum()),
            median_TV=float(g.total_variation.median()),mean_TV=float(g.total_variation.mean()),p90_TV=float(g.total_variation.quantile(.9)),
            missing_reference_class=int((g.reason=='heldout_class_missing_in_training').sum()),
            inadequate_evidence=int((g.reason=='insufficient_observed_evidence').sum()),
            numerical_failures=int((g.reason=='numerical_failure').sum())))
        for fold,h in g.groupby('fold'):
            folds.append(dict(task=task,method=method,fold=int(fold),mean_TV=float(h.total_variation.mean()),median_TV=float(h.total_variation.median()),attempts=len(h)))
        base=df[(df.task==task)&(df.method=='tuned_NNLS')]
        pair=g.merge(base,on=['task','fold','coverage_sample','replicate'],suffixes=('_method','_baseline'),validate='one_to_one')
        paired.append(dict(task=task,method=method,mean_paired_improvement=float((pair.total_variation_baseline-pair.total_variation_method).mean()),
                 lower_error_fraction=float((pair.total_variation_method<pair.total_variation_baseline).mean()),
                 independent_units='Study/donor groups; simulated replicates are not independent samples'))
    for (task,method,label),g in cell.groupby(['task','method','cell_type']):
        pos=g[g.evaluable&(g.true_fraction>0)];neg=g[g.evaluable&(g.true_fraction==0)]
        mae=float((pos.predicted_fraction-pos.true_fraction).abs().mean()) if len(pos) else None
        fp=float((neg.predicted_fraction>.05).mean()) if len(neg) else None
        support.append(dict(task=task,method=method,cell_type=label,positive_MAE=mae,false_positive_rate=fp,
            positive_cases=len(pos),negative_cases=len(neg),folds=int(pos.fold.nunique()),
            supported=bool(len(pos)>=30 and pos.fold.nunique()>=2 and mae is not None and mae<=.1 and fp is not None and fp<=.1)))
    for name,data in [('method_comparison',summary),('class_support',support),('paired_comparison',paired),('fold_comparison',folds)]:
        write_tsv(args.output/'source_data'/f'{name}.tsv',data)
    decisions=[]
    for task in args.tasks:
        baseline=next(r for r in summary if r['task']==task and r['method']=='tuned_NNLS')
        for method in ['TAPE_frozen','TAPE_adapted','neural_weighting_NNLS']:
            r=next(r for r in summary if r['task']==task and r['method']==method)
            improvement=1-r['median_TV']/baseline['median_TV']
            decisions.append(dict(task=task,method=method,relative_median_improvement=improvement,
                passes_development_error_gate=bool(r['median_TV']<=.15 and r['p90_TV']<=.30 and improvement>=.1 and r['numerical_failures']==0),
                supported_states=[s['cell_type'] for s in support if s['task']==task and s['method']==method and s['supported']]))
    write_json(args.output/'acceptance_decision.json',dict(decisions=decisions,independent_new_validation=False,
          clinical_accuracy_validated=False,figure4_changed=False,reason='Previously examined development folds; external sorted references are also a repeated check.'))
    return df,cell,summary,decisions


def render(df,cell,summary,decisions,args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'pdf.fonttype':42,'axes.labelcolor':'black'})
    names={'tuned_NNLS':'Tuned NNLS','static_weighted_QP':'Static weights + QP',
           'TAPE_frozen':'TAPE · before adaptation','TAPE_adapted':'TAPE · selected adaptation',
           'neural_weighting_NNLS':'Neural weights + NNLS'}
    colors=['#2876A8','#62A5B4','#E69F00','#D55E00','#8064A2']
    confusion=[]
    with PdfPages(args.output/'figures/TAPE_NNLS_comparison.pdf') as pdf:
        fig,axs=plt.subplots(1,len(args.tasks),figsize=(7*len(args.tasks),6),squeeze=False,layout='constrained')
        for ax,task in zip(axs[0],args.tasks):
            for i,method in enumerate(METHODS):
                r=next(r for r in summary if r['task']==task and r['method']==method)
                value=r['median_TV']*100
                ax.barh(i,value,color=colors[i]);ax.text(value+1,i,f'{value:.1f}',va='center',fontweight='bold',color='black')
            ax.set_yticks(range(len(METHODS)),[names[m] for m in METHODS]);ax.invert_yaxis();ax.set_xlim(0,108)
            ax.set_xlabel('Median mixture error (percentage points)');ax.set_title('Broad lineages' if task=='broad' else 'Fine reference states',fontsize=17,fontweight='bold')
            ax.spines[['top','right']].set_visible(False)
        pdf.savefig(fig);fig.savefig(args.output/'figures/TAPE_NNLS_comparison.png',dpi=180);plt.close(fig)
        epochs=pd.concat([pd.read_csv(p,sep='\t') for p in sorted((args.output/'models').glob('*/epochs.tsv'))],ignore_index=True)
        write_tsv(args.output/'source_data/training_epochs.tsv',epochs.where(pd.notna(epochs),None).to_dict('records'))
        for task in args.tasks:
            fig,axs=plt.subplots(1,2,figsize=(13,5.5),layout='constrained')
            for ax,kind in zip(axs,['TAPE','neural']):
                group=epochs[epochs.model.str.startswith(task+'_fold')&epochs.model.str.contains(kind)&epochs.model.str.endswith('inner')]
                for name,g in group.groupby('model'):
                    ax.plot(g.epoch,g.validation_mean_TV*100,lw=2,label=name.split('_fold')[1].split('_')[0])
                ax.set_xlabel('Epoch (fixed generated-minibatch budget)');ax.set_ylabel('Inner-validation mean mixture error (pp)')
                ax.set_title('TAPE' if kind=='TAPE' else 'Neural weighting + NNLS',fontweight='bold',fontsize=16)
                ax.legend(title='Fold');ax.spines[['top','right']].set_visible(False)
            pdf.savefig(fig);plt.close(fig)
        for task in args.tasks:
            for method in METHODS:
                g=cell[(cell.task==task)&(cell.method==method)];labels=sorted(g.cell_type.unique());predlabels=labels+['Not assessable']
                cm=np.zeros((len(labels),len(predlabels)),int)
                for _,case in g.groupby(['fold','coverage_sample','replicate']):
                    if case.true_fraction.max()<.99999:continue
                    truth=case.loc[case.true_fraction.idxmax(),'cell_type']
                    pred=case.loc[case.predicted_fraction.idxmax(),'cell_type'] if case.evaluable.all() else 'Not assessable'
                    cm[labels.index(truth),predlabels.index(pred)]+=1
                for i,t in enumerate(labels):
                    for j,p in enumerate(predlabels):confusion.append(dict(task=task,method=method,true_class=t,predicted_class=p,count=int(cm[i,j])))
                norm=cm/np.maximum(cm.sum(1,keepdims=True),1)
                fig,ax=plt.subplots(figsize=(12,10),layout='constrained');ax.imshow(norm,vmin=0,vmax=1,cmap='Blues')
                ax.set_xticks(range(len(predlabels)),predlabels,rotation=55,ha='right',fontsize=9);ax.set_yticks(range(len(labels)),labels,fontsize=9)
                for i in range(len(labels)):
                    for j in range(len(predlabels)):
                        if cm[i,j]:ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=8,color='white' if norm[i,j]>.6 else 'black',fontweight='bold')
                ax.set_title(f'{task.capitalize()} · {names[method]} · pure simulated references',fontsize=15,fontweight='bold')
                ax.set_xlabel('Predicted reference state');ax.set_ylabel('Simulated reference state');pdf.savefig(fig);plt.close(fig)
    write_tsv(args.output/'source_data/confusion_matrices.tsv',confusion)
    text=('TAPE-methylation and neural weighting + NNLS\n\n'
          'TAPE is adapted from the pinned RNA implementation, not a published methylation method. '\
          'Both learned methods use the same frozen markers, admitted references, coverage masks and simulated observations as the matched NNLS controls.\n'
          'Neural weighting uses a differentiable nonnegative sum-to-one QP with ridge 1e-6. The static-weight QP isolates the learned weights from the solver/constraint change.\n'
          'TAPE adaptation sees unlabeled synthetic cohorts of 12, one per native coverage mask. Each cohort starts from the same trained parameters; only inner labels select the adaptation budget.\n'
          'Missing reference classes and inadequate coverage remain in the primary denominator at total-variation error 1. Total variation is half the sum of absolute fraction errors; it is not classification accuracy.\n'
          'Outer study/donor folds and sorted external references were examined in earlier work. This is development evidence, not new independent validation. No significance test treats simulated mixtures as independent donors.\n\n'
          +pd.DataFrame(summary).to_string(index=False)+'\n\n'+json.dumps(decisions,indent=2)+'\n\n'
          'Patient predictions are exploratory conditional allocations among normal references. They are not blast fractions, tumor purity or validated whole-sample cell percentages. No new CpG calls, malignant reference admission, Figure 4 edits or changes to the existing models were made.\n')
    (args.output/'assessment_summary.txt').write_text(text)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path,default=DEFAULT);ap.add_argument('--device',default='cuda:0')
    ap.add_argument('--threads',type=int,default=4);ap.add_argument('--epochs',type=int,default=60)
    ap.add_argument('--minimum-epochs',type=int,default=10);ap.add_argument('--patience',type=int,default=8)
    ap.add_argument('--steps-per-epoch',type=int,default=75);ap.add_argument('--batch-size',type=int,default=64)
    ap.add_argument('--mixtures',type=int,default=48);ap.add_argument('--inner-mixtures',type=int,default=12)
    ap.add_argument('--tasks',nargs='+',choices=['broad','fine'],default=['broad','fine'])
    ap.add_argument('--folds',type=int,nargs='+',default=[0,1,2]);ap.add_argument('--adaptation-grid',type=int,nargs='+',default=[0,10,30])
    ap.add_argument('--skip-final',action='store_true')
    args=ap.parse_args();args.output=args.output.resolve()
    if not set(args.folds)<={0,1,2}:ap.error('Folds must be 0, 1, 2')
    if len(args.tasks)!=len(set(args.tasks)) or len(args.folds)!=len(set(args.folds)):ap.error('Duplicate tasks/folds are not allowed')
    if min(args.adaptation_grid)<0 or 0 not in args.adaptation_grid:ap.error('Adaptation budgets must be nonnegative and include zero')
    if min(args.threads,args.epochs,args.steps_per_epoch,args.batch_size,args.mixtures,args.inner_mixtures)<1:ap.error('Positive run budgets required')
    for name in ['inputs','models','source_data','figures','logs','provenance']:(args.output/name).mkdir(parents=True,exist_ok=True)
    lock=(args.output/'.run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    lock.write(str(os.getpid()));lock.flush()
    if (args.output/'completed.json').exists():raise SystemExit('Completed output is immutable; choose a new --output.')
    torch.set_num_threads(args.threads)
    if args.device.startswith('cuda'):
        if not torch.cuda.is_available():raise ValueError('CUDA requested but unavailable')
        torch.cuda.reset_peak_memory_stats()
    start=time.monotonic();cpu_start=time.process_time()
    config={k:(str(v) if isinstance(v,Path) else v) for k,v in vars(args).items()}
    dependencies=[stamp(Path(__file__)),stamp(Path(models.__file__)),stamp(Path(fits.__file__)),
        stamp(Path(API.__file__)),stamp(Path(TRAINING.__file__)),stamp(Path(__file__).with_name('retraining_common.py')),
        stamp(Path(__file__).with_name('refined_common.py')),stamp(models.VENDOR/'TAPE/provenance.json')]
    dependencies += [stamp(models.VENDOR/'TAPE'/name) for name in ['model.py','train.py','deconvolution.py','LICENSE']]
    dependencies += [stamp(p) for p in sorted((models.VENDOR/'python/qpth').rglob('*.py'))]
    inputs=[stamp(SOURCE/'inputs/references.npz'),stamp(SOURCE/'inputs/patients.npz')]
    old_policy=json.loads((NNLS/'inputs/policy.json').read_text())
    for item in old_policy['inputs']:verify(item)
    preserved=[stamp(ROOT/name) for name in ['Figure_4.pdf','Figure_4.svg','Figure_4.png','Supplementary_Table_Figure_4.csv']]
    import hashlib
    args.identity=hashlib.sha256(json.dumps(dict(config=config,dependencies=dependencies,inputs=inputs),sort_keys=True).encode()).hexdigest()
    args.reference_sha=inputs[0]['sha256']
    policy=dict(started_at=now(),config=config,dependencies=dependencies,inputs=inputs,preserved_figure=preserved,
        identity=args.identity,TAPE_upstream='poseidonchan/TAPE@8ffb2f4600e1cbc689c6b1b1f428e1ddac773c6e',
        methods=METHODS,adaptation_cohort_size=12,clinical_diagnoses_used=False,independent_new_validation=False,
        unknown_or_malignant_cell_fraction_estimation=False,torch=torch.__version__,numpy=np.__version__,
        GPU=torch.cuda.get_device_name() if args.device.startswith('cuda') else None,
        epochs_definition='One epoch is steps_per_epoch generated minibatches, not independent biological samples.')
    policy_path=args.output/'inputs/policy.json'
    if policy_path.exists() and json.loads(policy_path.read_text()).get('identity')!=args.identity:
        raise ValueError('Run inputs or code changed; select a new --output directory.')
    snapshots=[]
    for item in dependencies:
        original=Path(item['path'])
        snapshot=args.output/'provenance/code'/original.relative_to(ROOT)
        snapshot.parent.mkdir(parents=True,exist_ok=True)
        if snapshot.exists() and sha(snapshot)!=item['sha256']:raise ValueError('Archived code differs from run identity')
        if not snapshot.exists():snapshot.write_bytes(original.read_bytes())
        snapshots.append(dict(**stamp(snapshot),original_path=str(original)))
    policy['source_snapshots']=snapshots
    write_json(policy_path,policy)
    state(args,'loading_inputs');ref=load_npz(SOURCE/'inputs/references.npz');patient=load_npz(SOURCE/'inputs/patients.npz')
    rows,cells,selection,training=run_crossvalidation(ref,patient,args)
    state(args,'final_projection')
    if not args.skip_final:final_predictions(ref,patient,selection,training,args)
    df,cell,summary,decisions=summarize(rows,cells,args)
    state(args,'rendering');render(df,cell,summary,decisions,args)
    for item in preserved:verify(item)
    outputs=[stamp(p) for name in ['source_data','figures'] for p in sorted((args.output/name).glob('*')) if p.is_file()]
    write_json(args.output/'completed.json',dict(completed_at=now(),identity=args.identity,elapsed_seconds=time.monotonic()-start,
        cpu_seconds=time.process_time()-cpu_start,CPU_threads=args.threads,peak_RSS_GiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2,
        peak_GPU_allocated_GiB=torch.cuda.max_memory_allocated()/1024**3 if args.device.startswith('cuda') else 0,
        output_files=outputs,figure4_preserved=True,decisions=decisions))
    state(args,'complete',completed_at=now());print(pd.DataFrame(summary).to_string(index=False),flush=True)

if __name__=='__main__':main()
