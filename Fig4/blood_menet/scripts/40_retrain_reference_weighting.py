#!/usr/bin/env python3
"""Frozen-test comparison of added adult erythroid references and constrained losses.

This is development, not independent clinical validation. Previous held-out study
observations are byte-verified and reused. Only original inner validation selects
epochs and the final strategy. No patient diagnosis is used.
"""
from __future__ import annotations
import argparse, fcntl, gc, hashlib, json, os, resource, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from retraining_common import *
import nnls_refit_model as fits
import hybrid_methylation_models as models
API=module('24_compare_tape_nnls.py','reference_weighting_api')
OLD=ROOT/'blood_menet/hybrid_20261124'
SOURCE=ROOT/'blood_menet/retrained_20261123'
DEFAULT=ROOT/'blood_menet/retrained_20261125'
RECIPES={'broad':['added_reference','absence_penalty'], 'fine':['absence_penalty','parent_penalty']}

def update(args,stage,**kw):
    write_json(args.output/f'status_{args.task}.json',dict(updated_at=now(),pid=os.getpid(),stage=stage,task=args.task,**kw))

def objective(pred,y,mult,recipe,parents):
    loss=F.l1_loss(pred,y)+.001*mult.log().square().mean()
    if recipe in ['absence_penalty','parent_penalty']:
        # All absent classes are penalized equally; erythroid is never forced to zero.
        loss=loss+.05*(pred*(y==0)).sum(1).mean()
    if recipe=='parent_penalty':
        loss=loss+.15*F.l1_loss(pred@parents,y@parents)
    return loss

def partition(base,ref,task,fold):
    part=API.partition(base,task,fold,20261122+fold if fold>=0 else 20261222)
    part['labels']=ref[task]
    auxiliary=np.flatnonzero((ref['role']=='auxiliary_broad_only') & (ref[task]!='')) if task=='broad' else np.array([],int)
    for key in ['outer','train']:part[key]=np.concatenate([part[key],auxiliary])
    original_ix=part['ix'].copy()
    # Drop features missing in fitting signatures. This selection uses no validation values.
    st=fits.reference_statistics(ref,part['labels'],part['classes'],part['train'],original_ix)
    complete=np.isfinite(st['A'][:,st['supported']]).all(1)
    part['ix']=original_ix[complete];part['cache_positions']=np.flatnonzero(complete)
    if len(part['ix'])<100:raise ValueError('Insufficient observed training signatures')
    a,b,c=[set(ref['group'][part[k]]) for k in ['train','inner','test']]
    if a&b or a&c or b&c:raise ValueError('Study/donor leakage')
    part['original_features']=len(original_ix)
    return part

def fit_model(ref,patient,part,stats,ids,validation,recipe,tag,seed,args,epochs=None):
    folder=args.output/'models'/tag;folder.mkdir(parents=True,exist_ok=True)
    identity=dict(run=args.identity,recipe=recipe,seed=seed,epochs=epochs,
        groups=sorted(set(ref['group'][ids])),features=part['ix'].tolist())
    receipt_path=folder/'training.json'
    if receipt_path.exists():
        receipt=json.loads(receipt_path.read_text())
        if receipt['identity']!=identity:raise ValueError('Model identity differs: '+tag)
        verify(receipt['weights']);model=API.build_model('neural_weighting',stats,args.device)
        model.load_state_dict(torch.load(folder/'weights.pt',map_location=args.device,weights_only=True))
        return model,receipt
    torch.manual_seed(seed);model=API.build_model('neural_weighting',stats,args.device)
    optimizer=torch.optim.Adam(model.parameters(),lr=1e-3)
    sim=API.TRAINING.CoverageRobustSimulator(ref,patient,part['labels'],part['classes'],ids,
        API.feature_spec(part,stats),seed,args.device,True)
    supported_labels=np.array(part['classes'])[stats['supported']]
    parent_names=sorted(set(FINE_PARENT.get(c,c) for c in supported_labels))
    parents=torch.tensor([[float(FINE_PARENT.get(c,c)==parent) for parent in parent_names]
                          for c in supported_labels],device=args.device)
    target_epochs=epochs or args.epochs;best=float('inf');best_state=None;best_epoch=0;history=[];start=time.monotonic();bad=0
    for epoch in range(1,target_epochs+1):
        model.train();losses=[];attempts=accepted=updates=0
        for _ in range(args.steps_per_epoch):
            x,y,n=sim.draw(args.batch_size);attempts+=len(x)
            keep=((n>0).sum(1)>=50)&(n.sum(1)>=100)
            if not bool(keep.any()):continue
            x,y,n=x[keep],y[keep][:,stats['supported']],n[keep];accepted+=len(x)
            optimizer.zero_grad(set_to_none=True)
            pred,weights,mult=model(x,n)
            if not torch.isfinite(pred).all():raise ValueError('Nonfinite training QP')
            loss=objective(pred,y,mult,recipe,parents)
            if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
            loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5)
            if not torch.isfinite(norm):raise ValueError('Nonfinite gradient')
            optimizer.step();losses.append(float(loss.detach()));updates+=1
        if not updates:raise ValueError('No eligible training mixtures')
        score=None
        if validation is not None:
            pred,res=API.raw_predict(model,validation,stats,args)
            err,_,_=API.total_errors(pred,validation,stats,res);score=float(err.mean())
            if score<best-1e-5:
                best=score;best_epoch=epoch;bad=0
                best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            else:bad+=1
        else:best_epoch=epoch
        history.append(dict(model=tag,recipe=recipe,epoch=epoch,training_loss=float(np.mean(losses)),
            validation_mean_TV=score,attempted_mixtures=attempts,accepted_mixtures=accepted,
            optimizer_updates=updates,elapsed_seconds=time.monotonic()-start))
        write_tsv(folder/'epochs.tsv',history)
        update(args,'training',model=tag,epoch=epoch,max_epochs=target_epochs,validation_mean_TV=score)
        print(tag,'epoch',epoch,'loss',round(history[-1]['training_loss'],6),'inner_TV',score,flush=True)
        if validation is not None and epoch>=args.minimum_epochs and bad>=args.patience:break
    if best_state is not None:model.load_state_dict(best_state)
    model.eval();torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},folder/'weights.pt')
    receipt=dict(identity=identity,completed_at=now(),best_epoch=best_epoch,epochs_run=len(history),
        best_validation_mean_TV=None if validation is None else best,weights=stamp(folder/'weights.pt'),
        history=stamp(folder/'epochs.tsv'),elapsed_seconds=time.monotonic()-start,
        trained_profiles=len(ids),trained_groups=sorted(set(ref['group'][ids])))
    write_json(receipt_path,receipt);del sim;gc.collect()
    return model,receipt

def cached_test(part,task,fold):
    p=OLD/'inputs'/f'{task}_fold{fold}_evaluation.npz'
    receipt=json.loads(p.with_suffix('.json').read_text())
    if sha(p)!=receipt['sha256']:raise ValueError('Frozen test cache changed')
    data=load_npz(p)
    for k in ['x','n']:data[k]=data[k][:,part['cache_positions']]
    return data,stamp(p)

def run(ref,base,patient,args):
    rows=[];cells=[];chosen=[]
    for fold in [0,1,2]:
        part=partition(base,ref,args.task,fold)
        inner=API.stats_for(ref,part,part['train']);full=API.stats_for(ref,part,part['outer'])
        inner['classes']=full['classes']=part['classes']
        # Generate validation on original fitting-selected feature set before subsetting,
        # preserving original observations and the original inner donor partition.
        oldpart=API.partition(base,args.task,fold,20261122+fold)
        oldst=API.stats_for(base,oldpart,oldpart['train'])
        val=API.simulated(base,patient,oldpart,oldst,oldpart['inner'],20261124+1000+fold,12)
        for key in ['x','n']:val[key]=val[key][:,part['cache_positions']]
        test,cache=cached_test(part,args.task,fold)
        write_json(args.output/'provenance'/f'{args.task}_fold{fold}.json',dict(
            test_cache=cache,original_features=part['original_features'],retained_features=len(part['ix']),
            feature_selection='Complete observed signatures in fitting profiles only',
            training_groups=sorted(set(ref['group'][part['train']])),inner_groups=sorted(set(ref['group'][part['inner']])),
            outer_refit_groups=sorted(set(ref['group'][part['outer']])),test_groups=sorted(set(ref['group'][part['test']])),
            auxiliary_study_scope='Broad-only, fitting-only; no claim of progenitor-stage truth'))
        for recipe in RECIPES[args.task]:
            tag=f'{args.task}_fold{fold}_{recipe}'
            model,selection=fit_model(ref,patient,part,inner,part['train'],val,recipe,tag+'_inner',20261124+fold,args)
            del model;gc.collect();torch.cuda.empty_cache()
            model,receipt=fit_model(ref,patient,part,full,part['outer'],None,recipe,tag+'_refit',20261124+fold,args,selection['best_epoch'])
            pred,res=API.raw_predict(model,test,full,args)
            API.record_predictions(rows,cells,args.task,fold,recipe,pred,test,full,res)
            chosen.append(dict(task=args.task,fold=fold,recipe=recipe,best_epoch=selection['best_epoch'],
                inner_mean_TV=selection['best_validation_mean_TV'],features=len(part['ix'])))
            np.savez_compressed(args.output/'models'/f'{tag}_references.npz',**full,ix=part['ix'])
            write_tsv(args.output/'source_data'/f'{args.task}_heldout_mixtures.tsv',rows)
            write_tsv(args.output/'source_data'/f'{args.task}_heldout_cell_types.tsv',cells)
            write_tsv(args.output/'source_data'/f'{args.task}_selection.tsv',chosen)
            del model;gc.collect();torch.cuda.empty_cache()
        # Static reference fit separates reference information from learning.
        static=API.build_model('neural_weighting',full,args.device)
        pred,res=API.raw_predict(static,test,full,args,False)
        API.record_predictions(rows,cells,args.task,fold,'updated_static_QP',pred,test,full,res)
        del static;gc.collect();torch.cuda.empty_cache()
        write_tsv(args.output/'source_data'/f'{args.task}_heldout_mixtures.tsv',rows)
        write_tsv(args.output/'source_data'/f'{args.task}_heldout_cell_types.tsv',cells)
    selection=pd.DataFrame(chosen)
    scores=selection.groupby('recipe').inner_mean_TV.mean()
    recipe=str(scores.idxmin());epochs=max(1,int(selection[selection.recipe==recipe].best_epoch.median()))
    # Freeze selection BEFORE any new external validation or native sample projections.
    decision=dict(task=args.task,selected_recipe=recipe,epochs=epochs,selection='Mean original inner-validation TV across three folds',
        scores=scores.to_dict(),outer_errors_used_for_selection=False)
    write_json(args.output/'provenance'/f'{args.task}_final_selection.json',decision)
    part=partition(base,ref,args.task,-1);stats=API.stats_for(ref,part,part['outer']);stats['classes']=part['classes']
    model,receipt=fit_model(ref,patient,part,stats,part['outer'],None,recipe,f'{args.task}_final_{recipe}',20261224,args,epochs)
    ix=part['ix'];n=patient['sites'][:,ix].astype(np.float32)
    actual=dict(x=np.where(n>0,patient['X'][:,ix],API.feature_spec(part,stats)['imputation']),n=n,
        y=np.zeros((len(n),len(part['classes'])),np.float32),sample=patient['samples'],replicate=np.zeros(len(n),int))
    pred,res=API.raw_predict(model,actual,stats,args);_,valid,reasons=API.total_errors(pred,actual,stats,res)
    projections=[]
    for i,sid in enumerate(patient['samples']):
        for j,cell in enumerate(part['classes']):
            projections.append(dict(sample=str(sid),task=args.task,method=recipe,cell_type=cell,
                display_label='Erythroid lineage (cultured reference included)' if args.task=='broad' and cell=='Erythroid progenitor' else cell,
                fraction=float(pred[i,j]) if valid[i] else None,assessable=bool(valid[i]),
                observed_regions=int((n[i]>0).sum()),observed_CpGs=int(n[i].sum()),
                clinical_fraction_validated=False,status='exploratory_normal_reference_allocation' if valid[i] else str(reasons[i])))
    write_tsv(args.output/'source_data'/f'{args.task}_patient_projections.tsv',projections)
    np.savez_compressed(args.output/'models'/f'{args.task}_final_references.npz',**stats,ix=ix)
    return decision

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path,default=DEFAULT);ap.add_argument('--task',choices=['broad','fine'],required=True)
    ap.add_argument('--device',default='cuda:0');ap.add_argument('--threads',type=int,default=4)
    ap.add_argument('--epochs',type=int,default=60);ap.add_argument('--minimum-epochs',type=int,default=10)
    ap.add_argument('--patience',type=int,default=8);ap.add_argument('--steps-per-epoch',type=int,default=75)
    ap.add_argument('--batch-size',type=int,default=64)
    args=ap.parse_args();args.output=args.output.resolve()
    if min(args.threads,args.epochs,args.minimum_epochs,args.patience,args.steps_per_epoch,args.batch_size)<1:ap.error('Positive budgets required')
    for folder in ['models','source_data','provenance','logs','figures']:(args.output/folder).mkdir(parents=True,exist_ok=True)
    lock=(args.output/f'.{args.task}.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    completion=args.output/f'completed_{args.task}.json'
    if completion.exists():raise SystemExit('Completed run is immutable; select a new output.')
    torch.set_num_threads(args.threads)
    if not args.device.startswith('cuda') or not torch.cuda.is_available():raise ValueError('This run requires an available CUDA GPU')
    torch.cuda.set_per_process_memory_fraction(.30);torch.cuda.reset_peak_memory_stats()
    start=time.monotonic();cpu=time.process_time()
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    files=[Path(__file__),Path(API.__file__),Path(API.API.__file__),Path(API.TRAINING.__file__),Path(fits.__file__),Path(models.__file__),
        args.output/'inputs/references.npz',args.output/'provenance/adult_erythroid_preparation.json',SOURCE/'inputs/references.npz',SOURCE/'inputs/patients.npz']
    dependency=[stamp(p) for p in files]
    config['dependencies']=dependency
    args.identity=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    policy=args.output/'provenance'/f'policy_{args.task}.json'
    if policy.exists() and json.loads(policy.read_text())['identity']!=args.identity:raise ValueError('Run inputs/code changed; use a new output')
    preserved=[stamp(ROOT/p) for p in ['Figure_4.pdf','Figure_4.svg','Figure_4.png','Supplementary_Table_Figure_4.csv']]
    write_json(policy,dict(identity=args.identity,started_at=now(),config=config,preserved_figure=preserved,
        recipes=RECIPES[args.task],independent_new_validation=False,patient_diagnoses_used=False,
        epochs_definition='75 generated minibatches per epoch; mixtures are not independent donors',
        GPU=torch.cuda.get_device_name(),torch=torch.__version__,absence_penalty=.05,parent_penalty=.15,
        auxiliary_erythroblasts='Broad erythroid lineage only; no fine labels assigned',
        promotion='Only after paired error, false-positive, sensitivity, and existing support gates are assessed'))
    snapshot=args.output/'provenance/code'/f'{args.task}_40_retrain_reference_weighting.py'
    snapshot.parent.mkdir(parents=True,exist_ok=True);snapshot.write_bytes(Path(__file__).read_bytes())
    update(args,'loading_inputs');base=load_npz(SOURCE/'inputs/references.npz');ref=load_npz(args.output/'inputs/references.npz');patient=load_npz(SOURCE/'inputs/patients.npz')
    decision=run(ref,base,patient,args)
    for entry in preserved:verify(entry)
    write_json(completion,dict(completed_at=now(),identity=args.identity,decision=decision,
        CPU_threads=args.threads,elapsed_seconds=time.monotonic()-start,cpu_seconds=time.process_time()-cpu,
        peak_RSS_GiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2,
        peak_GPU_allocated_GiB=torch.cuda.max_memory_allocated()/1024**3,figure4_preserved=True))
    update(args,'complete',decision=decision)

if __name__=='__main__':main()
