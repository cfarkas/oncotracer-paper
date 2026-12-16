#!/usr/bin/env python3
"""Train growing audited reference snapshots on fixed development observations."""
import argparse,fcntl,gc,hashlib,json,os,resource,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from retraining_common import *
import nnls_refit_model as fits
import hybrid_methylation_models as models
RUN=module('40_retrain_reference_weighting.py','fine_expansion_fit')
API=RUN.API
SOURCE=ROOT/'blood_menet/retrained_20261123'
DEFAULT=ROOT/'blood_menet/fine_reference_expansion_20261125'
RECIPES=['added_reference','absence_penalty','parent_penalty']

def partition(base,ref,fold):
    part=API.partition(base,'fine',fold,20261122+fold if fold>=0 else 20261222)
    part['labels']=ref['fine']
    aux=np.flatnonzero((ref['role']=='auxiliary_fine_reference')&(ref['fine']!=''))
    for k in ['outer','train']:part[k]=np.concatenate([part[k],aux])
    original=part['ix'].copy()
    st=fits.reference_statistics(ref,part['labels'],part['classes'],part['train'],original)
    keep=np.isfinite(st['A'][:,st['supported']]).all(1)
    part['ix']=original[keep];part['cache_positions']=np.flatnonzero(keep);part['original_features']=len(original)
    if len(part['ix'])<100:raise ValueError('Insufficient observed reference markers')
    splits=[set(ref['group'][part[k]]) for k in ['train','inner','test']]
    reserved=set(ref['group'][ref['role']=='unseen_donor_check'])
    if any(splits[i]&splits[j] for i,j in [(0,1),(0,2),(1,2)]) or any(g&reserved for g in splits):
        raise ValueError('Donor/study leakage')
    return part

def run(base,ref,patient,args):
    rows=[];cells=[];selection=[]
    for fold in [0,1,2]:
        RUN.update(args,'building_fold_references',fold=fold)
        print(f'[fold] Preparing fold {fold+1}/3 with training-only signatures',flush=True)
        part=partition(base,ref,fold);inner=API.stats_for(ref,part,part['train']);full=API.stats_for(ref,part,part['outer'])
        inner['classes']=full['classes']=part['classes']
        oldpart=API.partition(base,'fine',fold,20261122+fold);oldstats=API.stats_for(base,oldpart,oldpart['train'])
        val=API.simulated(base,patient,oldpart,oldstats,oldpart['inner'],20261124+1000+fold,12)
        for k in ['x','n']:val[k]=val[k][:,part['cache_positions']]
        test,cache=RUN.cached_test(part,'fine',fold)
        write_json(args.output/'provenance'/f'fine_fold{fold}.json',dict(test_cache=cache,
            original_features=part['original_features'],retained_features=len(part['ix']),
            fitting_groups=sorted(set(ref['group'][part['train']])),inner_groups=sorted(set(ref['group'][part['inner']])),
            outer_refit_groups=sorted(set(ref['group'][part['outer']])),test_groups=sorted(set(ref['group'][part['test']])),
            reserved_new_donors=sorted(set(ref['group'][ref['role']=='unseen_donor_check'])),
            feature_selection='Original fitting-selected features; remove incomplete fitting signatures only',
            auxiliary_scope='Audited auxiliary references frozen in incremental_reference_preparation.json; fitting only'))
        for recipe in RECIPES:
            tag=f'fine_fold{fold}_{recipe}'
            model,chosen=RUN.fit_model(ref,patient,part,inner,part['train'],val,recipe,tag+'_inner',20261124+fold,args)
            del model;gc.collect();torch.cuda.empty_cache()
            model,receipt=RUN.fit_model(ref,patient,part,full,part['outer'],None,recipe,tag+'_refit',20261124+fold,args,chosen['best_epoch'])
            pred,res=API.raw_predict(model,test,full,args)
            API.record_predictions(rows,cells,'fine',fold,recipe,pred,test,full,res)
            selection.append(dict(task='fine',fold=fold,recipe=recipe,best_epoch=chosen['best_epoch'],inner_mean_TV=chosen['best_validation_mean_TV'],features=len(part['ix'])))
            np.savez_compressed(args.output/'models'/f'{tag}_references.npz',**full,ix=part['ix'])
            for name,table in [('fine_heldout_mixtures',rows),('fine_heldout_cell_types',cells),('fine_selection',selection)]:write_tsv(args.output/'source_data'/f'{name}.tsv',table)
            del model;gc.collect();torch.cuda.empty_cache()
        static=API.build_model('neural_weighting',full,args.device)
        pred,res=API.raw_predict(static,test,full,args,False)
        API.record_predictions(rows,cells,'fine',fold,'updated_static_QP',pred,test,full,res)
        for name,table in [('fine_heldout_mixtures',rows),('fine_heldout_cell_types',cells)]:write_tsv(args.output/'source_data'/f'{name}.tsv',table)
        del static;gc.collect();torch.cuda.empty_cache()
    scores=pd.DataFrame(selection).groupby('recipe').inner_mean_TV.mean();recipe=str(scores.idxmin())
    epochs=max(1,int(pd.DataFrame(selection).query('recipe == @recipe').best_epoch.median()))
    decision=dict(task='fine',selected_recipe=recipe,epochs=epochs,selection='Mean original inner-validation TV across three original study/donor folds',
        scores=scores.to_dict(),outer_errors_used_for_selection=False,new_donor_check_used_for_selection=False)
    write_json(args.output/'provenance/fine_final_selection.json',decision)
    part=partition(base,ref,-1);stats=API.stats_for(ref,part,part['outer']);stats['classes']=part['classes']
    model,receipt=RUN.fit_model(ref,patient,part,stats,part['outer'],None,recipe,f'fine_final_{recipe}',20261224,args,epochs)
    ix=part['ix'];n=patient['sites'][:,ix].astype(np.float32)
    actual=dict(x=np.where(n>0,patient['X'][:,ix],API.feature_spec(part,stats)['imputation']),n=n,
        y=np.zeros((len(n),len(part['classes'])),np.float32),sample=patient['samples'],replicate=np.zeros(len(n),int))
    pred,res=API.raw_predict(model,actual,stats,args);_,valid,reasons=API.total_errors(pred,actual,stats,res)
    projections=[]
    for i,sid in enumerate(patient['samples']):
        for j,label in enumerate(part['classes']):
            projections.append(dict(sample=str(sid),task='fine',method=recipe,cell_type=label,fraction=float(pred[i,j]) if valid[i] else None,
                assessable=bool(valid[i]),observed_regions=int((n[i]>0).sum()),observed_CpGs=int(n[i].sum()),
                clinical_fraction_validated=False,status='exploratory_normal_reference_allocation' if valid[i] else str(reasons[i])))
    write_tsv(args.output/'source_data/fine_patient_projections.tsv',projections)
    np.savez_compressed(args.output/'models/fine_final_references.npz',**stats,ix=ix)
    return decision

def main():
    import datetime, subprocess, sys
    import incremental_references as references
    import incremental_assessment as assessment
    global RECIPES
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path,help='New experiment directory; omitted creates a timestamped run')
    ap.add_argument('--registry',type=Path,default=references.REGISTRY)
    ap.add_argument('--run',action='store_true',help='Train and evaluate; otherwise only prepare the snapshot')
    ap.add_argument('--update-figure',action='store_true',help='Publish only if all development promotion gates pass')
    ap.add_argument('--assess-only',type=Path,help='Compare a completed fine-reference experiment without training')
    ap.add_argument('--device',default='cuda:0');ap.add_argument('--threads',type=int,default=4)
    ap.add_argument('--epochs',type=int,default=120);ap.add_argument('--minimum-epochs',type=int,default=10)
    ap.add_argument('--patience',type=int,default=16);ap.add_argument('--steps-per-epoch',type=int,default=75)
    ap.add_argument('--batch-size',type=int,default=64)
    ap.add_argument('--log-every',type=int,default=10,help='Print minibatch progress every N batches; first/last always shown')
    ap.add_argument('--recipes',nargs='+',choices=RECIPES,default=RECIPES)
    args=ap.parse_args()
    if args.update_figure and not (args.run or args.assess_only):ap.error('--update-figure requires --run or --assess-only')
    if args.assess_only:
        decision=assessment.promotion_decision(args.assess_only)
        print(json.dumps(decision,indent=2),flush=True)
        if args.update_figure and decision['eligible']:
            subprocess.run(['bash',str(ROOT/'09_update_figure4.sh'),'--candidate',str(args.assess_only.resolve())],check=True)
        return
    if min(args.threads,args.epochs,args.minimum_epochs,args.patience,args.steps_per_epoch,args.batch_size,args.log_every)<1:ap.error('Positive budgets required')
    if len(set(args.recipes))!=len(args.recipes):ap.error('Duplicate recipes')
    # The static comparator and report use the unpenalized refit as a control.
    if 'added_reference' not in args.recipes:ap.error('Include added_reference as the matched control')
    RECIPES=list(args.recipes)
    args.output=(args.output or ROOT/'blood_menet/incremental_runs'/datetime.datetime.now().strftime('%Y%m%dT%H%M%S')).resolve()
    args.output.mkdir(parents=True,exist_ok=True);args.task='fine'
    lock=(args.output/'.fine.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    import incremental_progress
    progress=incremental_progress.install(RUN,API,args)
    progress(args,'preparing_reference_snapshot')
    print('[stage] Preparing and checking reference snapshot',flush=True)
    ready=references.prepare(args.output,args.registry)
    print(json.dumps({k:ready[k] for k in ['fitting_profiles','fitting_studies','added_profiles','admitted_bundles','pending_by_reason']},indent=2),flush=True)
    if not args.run:
        print('Prepared snapshot only. Add --run using this --output to train it.',flush=True);return
    torch.set_num_threads(args.threads)
    if args.device.startswith('cuda'):
        if not torch.cuda.is_available():raise ValueError('CUDA requested but unavailable')
        torch.cuda.set_per_process_memory_fraction(.30);torch.cuda.reset_peak_memory_stats()
    start=time.monotonic();cpu=time.process_time()
    dependencies=[Path(__file__),Path(references.__file__),Path(assessment.__file__),Path(incremental_progress.__file__),Path(RUN.__file__),Path(API.__file__),
        Path(API.API.__file__),Path(API.TRAINING.__file__),Path(fits.__file__),Path(models.__file__),
        Path(__file__).with_name('retraining_common.py'),Path(__file__).with_name('refined_common.py'),
        args.output/'inputs/references.npz',SOURCE/'inputs/references.npz',SOURCE/'inputs/patients.npz']
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items() if k not in ['update_figure','run','assess_only','log_every']}
    config['dependencies']=[stamp(p) for p in dependencies]
    code_snapshots=references.archive_code(args.output,config['dependencies'])
    args.identity=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    preserved=[stamp(ROOT/p) for p in ['Figure_4.pdf','Figure_4.svg','Figure_4.png','Supplementary_Table_Figure_4.csv']]
    policy=args.output/'provenance/policy_fine.json'
    if policy.exists() and json.loads(policy.read_text())['identity']!=args.identity:raise ValueError('Inputs/configuration changed; use a new output directory')
    if not policy.exists():write_json(policy,dict(identity=args.identity,started_at=now(),config=config,preserved_figure=preserved,recipes=RECIPES,
        source_snapshots=code_snapshots,GPU=torch.cuda.get_device_name() if args.device.startswith('cuda') else None,torch=torch.__version__,
        patient_diagnoses_used=False,patient_calls_changed=False,reference_preparation=stamp(args.output/'provenance/incremental_reference_preparation.json'),
        promotion='All criteria in promotion_decision.json must pass; no automatic clinical accuracy claim'))
    if not (args.output/'completed_fine.json').exists():
        progress(args,'loading_reference_matrices')
        print('[inputs] Loading frozen development references',flush=True)
        base=load_npz(SOURCE/'inputs/references.npz')
        print('[inputs] Loading this run reference snapshot',flush=True)
        ref=load_npz(args.output/'inputs/references.npz')
        print('[inputs] Loading the 12 patient coverage masks',flush=True)
        patient=load_npz(SOURCE/'inputs/patients.npz')
        decision=run(base,ref,patient,args)
        for item in preserved:verify(item)
        write_json(args.output/'completed_fine.json',dict(completed_at=now(),identity=args.identity,decision=decision,CPU_threads=args.threads,
            elapsed_seconds=time.monotonic()-start,cpu_seconds=time.process_time()-cpu,peak_RSS_GiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2,
            peak_GPU_allocated_GiB=torch.cuda.max_memory_allocated()/1024**3 if args.device.startswith('cuda') else 0,figure4_preserved=True))
    if not (args.output/'report_complete.json').exists():
        progress(args,'donor_validation_and_report')
        print('[stage] Held-out donor checks, subtype metrics, epoch curves and confusion matrices',flush=True)
        assessment.report(args.output,args.device)
    progress(args,'promotion_assessment')
    print('[stage] Comparing the candidate with the current best completed experiment',flush=True)
    decision=assessment.promotion_decision(args.output)
    RUN.update(args,'complete',promotion_eligible=decision['eligible'])
    print(json.dumps(decision,indent=2),flush=True)
    if args.update_figure and decision['eligible']:
        progress(args,'updating_and_validating_figure')
        subprocess.run(['bash',str(ROOT/'09_update_figure4.sh'),'--candidate',str(args.output)],check=True)
    elif args.update_figure:print('Figure 4 retained: candidate did not pass every promotion gate.',flush=True)

if __name__=='__main__':main()
