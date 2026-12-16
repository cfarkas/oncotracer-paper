#!/usr/bin/env python3
"""Retrain sparse mixture models and compare frozen/new models on identical held-out cases."""
import argparse, collections, shutil, sys, time, resource
import numpy as np
import pandas as pd
import torch
from retraining_common import *

train=module('11_train_refined_models.py','frozen_model_api')
OriginalSimulator=train.Simulator
SITE_WEIGHT=None
MAXIMUM=12000
PER_PAIR=384


def select_features(ref,labels,classes,groups,hierarchical=False,published_only=False,maximum=None):
    """Select only from fitting profiles; favor observed, lineage-specific contrasts."""
    A=train.node_means(ref,labels,classes,groups)
    supported=np.isfinite(A).any(axis=0)
    valid=np.isfinite(A[:,supported]).all(axis=1)
    if published_only:
        original=set(load_npz(PREVIOUS/'inputs/references.npz')['features'])
        valid &= np.array([f in original for f in ref['features']])
    presence=np.zeros(A.shape,np.float32)
    for k,label in enumerate(classes):
        ids=groups[labels[groups]==label]
        if len(ids):
            presence[:,k]=np.mean([np.isfinite(ref['beta'][ids[ref['study'][ids]==s]]).mean(0)
                                   for s in sorted(set(ref['study'][ids]))],axis=0)
    sets=[('all',np.flatnonzero(supported))]
    if hierarchical:
        sets += [(p,np.array([i for i,c in enumerate(classes) if FINE_PARENT[c]==p and supported[i]]))
                 for p in sorted(set(FINE_PARENT[c] for c in classes))]
    coverage=np.ones(len(A),np.float32) if SITE_WEIGHT is None else SITE_WEIGHT
    ranking=np.zeros(len(A),np.float32); chosen=set(); reasons=[]
    for node,indices in sets:
        for k,i in enumerate(indices):
            for j in indices[k+1:]:
                effect=np.abs(A[:,i]-A[:,j])
                eligible=np.flatnonzero(valid & (effect>=.15) & (presence[:,i]>=.10) & (presence[:,j]>=.10))
                score=effect*np.sqrt(presence[:,i]*presence[:,j])*np.sqrt(.01+coverage)
                picks=eligible[np.argsort(-score[eligible],kind='stable')[:PER_PAIR]]
                priority=score[picks]*(1.25 if node!='all' else 1)
                chosen.update(picks.tolist());ranking[picks]=np.maximum(ranking[picks],priority)
                reasons.append(dict(node=node,left=classes[i],right=classes[j],eligible=len(eligible),selected=len(picks)))
    ix=np.array(sorted(chosen),np.int64); limit=MAXIMUM if maximum is None else maximum
    if len(ix)>limit:ix=np.sort(ix[np.argsort(-ranking[ix],kind='stable')[:limit]])
    if len(ix)<100:raise ValueError('Insufficient audited lineage markers')
    A=A[ix]; impute=np.nanmean(A[:,supported],axis=1).astype(np.float32)
    return dict(ix=ix,A=A,imputation=impute,supported=supported,reasons=reasons)


class CoverageRobustSimulator(OriginalSimulator):
    """Pool observed fitting-donor values; keep reference-missingness independent of mixture labels."""
    def draw(self,n,sample=None):
        if not self.training:return super().draw(n,sample)
        weights=train.mixture_weights(self.rng,n,self.available,len(self.classes))
        w=torch.as_tensor(weights,device=self.device)
        beta=torch.zeros((n,len(self.ix)),device=self.device)
        valid=torch.ones_like(beta,dtype=torch.bool)
        for k in self.available:
            ids,p=self.pools[k]
            chosen=self.rng.choice(ids,(n,3),p=p)
            values=self.Bt[chosen]; observed=self.validt[chosen]
            den=observed.sum(1)
            pooled=values.sum(1)/den.clamp_min(1)
            beta += w[:,k,None]*pooled
            # Applied also to absent mixture classes: missingness cannot directly identify labels.
            valid &= den>0
        pi=self.rng.integers(len(self.n),size=n) if sample is None else np.full(n,sample)
        counts=self.nt[pi].clone(); counts[~valid]=0
        retention=.35+.65*torch.rand((n,1),generator=self.generator,device=self.device)
        counts=torch.binomial(counts,retention.expand_as(counts),generator=self.generator)
        beta=(beta+.01*torch.randn(beta.shape,generator=self.generator,device=self.device)).clamp(0,1)
        methylated=torch.binomial(counts,beta,generator=self.generator)
        x=torch.where(counts>0,methylated/counts.clamp_min(1),self.it)
        return x,w,counts


def configure(patient):
    global SITE_WEIGHT
    SITE_WEIGHT=(patient['sites']>0).mean(0).astype(np.float32)
    train.BASE=BASE;train.status=status
    train.select_features=select_features;train.Simulator=CoverageRobustSimulator


def retain_celfie():
    """Validate and reuse unchanged native-read fits, never describe them as newly trained."""
    source=FROZEN/'provenance/celfie_assessment.json'; cohort=json.loads(source.read_text())
    verify(cohort['source']);verify(cohort['script'])
    seen=set()
    for item in cohort['receipts']:
        verify(item);receipt=json.loads(Path(item['path']).read_text())
        for entry in [*receipt['outputs'],*[v for v in receipt['inputs'].values() if isinstance(v,dict) and 'sha256' in v]]:
            identity=(entry['path'],entry['sha256'])
            if identity not in seen:verify(entry);seen.add(identity)
        if not (receipt['no_pseudo_reads'] and receipt['no_per_region_beta_duplication']):raise ValueError('Invalid within-read provenance')
    celfie=module('12_assess_celfie_ish.py','celfie_retraining_check');celfie.BASE=BASE;write_json(BASE/'provenance/celfie_native_parity.json',celfie.verify_native_parity())
    for suffix in ['coverage','fractions','heldout_patterns','summary']:
        name='celfie_ish_'+suffix+'.tsv';shutil.copy2(FROZEN/'source_data'/name,BASE/'source_data'/name)
    write_json(BASE/'provenance/celfie_assessment.json',dict(status='verified_reuse',verified_at=now(),
        original_completion=cohort['completed_at'],original_receipt=stamp(source),patients=12,
        reason='Identical native reads and exact per-CpG atlas; array/HSC regional references do not supply a new fine-type per-CpG atlas.',
        newly_trained=False,clinical_cell_fraction_accuracy_established=False))


def evaluate(ref,patient,args):
    rows=[];per_class=[]
    prior_studies=set(load_npz(FROZEN/'inputs/references.npz')['study'])-{'GSE35069'}
    for task in ['broad','fine']:
        labels=ref[task];classes=sorted(set(labels[(ref['role']=='train')&(labels!='')]))
        methods=methods_for_task(task)
        for fold in range(3):
            outer,test=train.groups_for(ref,labels,fold)
            models={method:train.load_model(BASE/'models'/f'{task}_{method}_fold{fold}_seed{20261122+fold}',args.device) for method in methods}
            models.update({'previous_'+method:train.load_model(FROZEN/'models'/f'{task}_{previous_method(method)}_fold{fold}_seed{20261122+fold}',args.device) for method in methods})
            for model in models.values():
                if model['classes']!=classes:raise ValueError('Frozen and current taxonomies differ')
                if set(ref['group'][test])&set(model['receipt']['inputs']['train_groups']):raise ValueError('Frozen/new model leaks a held-out group')
                if set(ref['group'][test])&set(model['receipt']['inputs']['validation_groups']):raise ValueError('Held-out group used for early stopping')
            initial=outer[np.isin(ref['study'][outer],sorted(prior_studies))]
            feature_sets={method:model['features'] for method,model in models.items()}
            feature_sets.update({'NNLS_matched_'+method:models[method]['features'] for method in methods})
            feature_sets['NNLS_all_seven_studies']=select_features(ref,labels,classes,outer,hierarchical=task=='fine')
            feature_sets['NNLS_prior_five_studies']=select_features(ref,labels,classes,initial,hierarchical=task=='fine')
            union=np.unique(np.concatenate([f['ix'] for f in feature_sets.values()])); A=train.node_means(ref,labels,classes,outer)[union]
            impute=np.nanmean(A,axis=1);impute=np.where(np.isfinite(impute),impute,.5).astype(np.float32)
            simulator=OriginalSimulator(ref,patient,labels,classes,test,dict(ix=union,imputation=impute),20261122+900000+fold,args.device,False)
            lookup={int(v):i for i,v in enumerate(union)}
            for pi,sid in enumerate(patient['samples']):
                x,y,n=[a.cpu().numpy() for a in simulator.draw(args.mixtures,pi)]
                for method,features in feature_sets.items():
                    sub=np.array([lookup[int(v)] for v in features['ix']]);xx=x[:,sub];nn=n[:,sub].copy()
                    if method not in models:
                        supported=np.isfinite(features['A']).any(0);nn[:,~np.isfinite(features['A'][:,supported]).all(1)]=0
                    xx=np.where(nn>0,xx,features['imputation'])
                    if method in models:pred=train.predict(models[method]['model'],xx,nn,args.device)
                    else:
                        pred=np.full((len(x),len(classes)),np.nan);supported=np.isfinite(features['A']).any(0)
                        for j in range(len(x)):
                            v=train.baseline(features['A'][:,supported],xx[j],nn[j])
                            if v is not None:pred[j]=0;pred[j,supported]=v
                    for j in range(len(x)):
                        enough=(nn[j]>0).sum()>=50 and nn[j].sum()>=100
                        represented=not np.any((y[j]>0)&~features['supported'])
                        reason='heldout_class_missing_in_training' if not represented else 'insufficient_observed_evidence' if not enough else 'numerical_failure' if not np.isfinite(pred[j]).all() else ''
                        tv=float(np.abs(pred[j]-y[j]).sum()/2) if not reason else 1.
                        rows.append(dict(task=task,fold=fold,coverage_sample=str(sid),replicate=j,method=method,evaluable=not bool(reason),reason=reason,
                            total_variation=tv,observed_regions=int((nn[j]>0).sum()),simulated_CpGs=int(nn[j].sum())))
                        for k,c in enumerate(classes):
                            per_class.append(dict(task=task,fold=fold,coverage_sample=str(sid),replicate=j,method=method,cell_type=c,
                                true_fraction=float(y[j,k]),predicted_fraction=float(pred[j,k]) if np.isfinite(pred[j,k]) else None,evaluable=not bool(reason)))
            del simulator,models
            if args.device.startswith('cuda'):torch.cuda.empty_cache()
            print('Evaluated identical cases',task,'fold',fold,flush=True)
    write_tsv(BASE/'source_data/heldout_mixtures.tsv',rows);write_tsv(BASE/'source_data/heldout_cell_types.tsv',per_class)
    df=pd.DataFrame(rows);cell=pd.DataFrame(per_class);summaries=[];support=[]
    for (task,method),g in df.groupby(['task','method']):
        error=g.total_variation;shared=g[g.reason!='heldout_class_missing_in_training'].total_variation
        summaries.append(dict(task=task,method=method,attempted=len(g),evaluable=int(g.evaluable.sum()),median_TV=float(error.median()),
            p90_TV=float(error.quantile(.9)),mean_TV=float(error.mean()),shared_class_median_TV=float(shared.median()) if len(shared) else None,
            structurally_unrepresented=int((g.reason=='heldout_class_missing_in_training').sum())))
    for (task,method,label),g in cell.groupby(['task','method','cell_type']):
        pos=g[g.evaluable & (g.true_fraction>0)];neg=g[g.evaluable & (g.true_fraction==0)]
        mae=float((pos.predicted_fraction-pos.true_fraction).abs().mean()) if len(pos) else None
        fp=float((neg.predicted_fraction>.05).mean()) if len(neg) else None;folds=int(pos.fold.nunique())
        support.append(dict(task=task,method=method,cell_type=label,evaluable_positive=len(pos),folds=folds,positive_MAE=mae,false_positive_rate=fp,
            supported=bool(len(pos)>=30 and folds>=2 and mae is not None and mae<=.10 and fp is not None and fp<=.10)))
    write_tsv(BASE/'source_data/method_comparison.tsv',summaries);write_tsv(BASE/'source_data/class_support.tsv',support)
    comparisons=[]
    for task in ['broad','fine']:
        for method in methods_for_task(task):
            a=df[(df.task==task)&(df.method==method)];b=df[(df.task==task)&(df.method=='previous_'+method)]
            paired=a.merge(b,on=['task','fold','coverage_sample','replicate'],suffixes=('_new','_previous'),validate='one_to_one')
            both=paired.evaluable_new & paired.evaluable_previous
            comparisons.append(dict(task=task,method=method,attempts=len(paired),both_evaluable=int(both.sum()),
                previous_median_TV=float(paired.total_variation_previous.median()),new_median_TV=float(paired.total_variation_new.median()),
                mean_paired_improvement=float((paired.total_variation_previous-paired.total_variation_new).mean()),
                both_evaluable_mean_improvement=float((paired.loc[both,'total_variation_previous']-paired.loc[both,'total_variation_new']).mean()) if both.any() else None,
                interpretation='Same held-out references, mixture fractions, native coverage masks and simulated observations; synthetic mixtures are not independent clinical truth'))
    write_tsv(BASE/'source_data/previous_vs_retrained.tsv',comparisons)
    return summaries,support


def methods_for_task(task):
    return ['coverage_flat'] if task=='broad' else ['value_only','coverage_flat','coverage_hierarchy','coverage_single_profile']


def previous_method(method):
    return 'coverage_flat' if method=='coverage_single_profile' else method


def fit_model(ref,patient,task,method,fold,seed,args):
    labels=ref[task];classes=sorted(set(labels[(ref['role']=='train')&(labels!='')]))
    outer,_=train.groups_for(ref,labels,fold);fit,inner=train.inner_groups(ref,labels,outer,seed)
    features=select_features(ref,labels,classes,fit,hierarchical=method=='coverage_hierarchy')
    name=f'{task}_{method}_fold{fold}_seed{seed}';folder=BASE/'models'/name;folder.mkdir(parents=True,exist_ok=True)
    identity=dict(reference=sha(BASE/'inputs/references.npz'),patient=sha(BASE/'inputs/patients.npz'),script=sha(__file__),
        frozen_model_library=stamp(Path(__file__).with_name('11_train_refined_models.py')),
        common=stamp(Path(__file__).with_name('retraining_common.py')),policy=sha(BASE/'inputs/policy.json'),
        task=task,method=method,fold=fold,seed=seed,max_steps=args.max_steps,batch_size=args.batch_size,
        features=features['ix'].tolist(),train_groups=sorted(set(ref['group'][fit])),validation_groups=sorted(set(ref['group'][inner])))
    receipt=folder/'training.json';device=args.device
    if receipt.exists():
        old=json.loads(receipt.read_text())
        if old['inputs']!=identity:raise ValueError('Completed model identity changed: '+name)
        return train.load_model(folder,device)
    torch.manual_seed(seed);model=train.CompositionNet(len(features['ix']),classes,method).to(device)
    simulator=OriginalSimulator if method=='coverage_single_profile' else CoverageRobustSimulator
    training=simulator(ref,patient,labels,classes,fit,features,seed,device,True)
    validation=OriginalSimulator(ref,patient,labels,classes,inner,features,seed+100000,device,False)
    vx,vy,vn=validation.draw(512);good=((vn>0).sum(1)>=50)&(vn.sum(1)>=100)
    if good.sum()<8:raise ValueError('Insufficient independent inner validation')
    vx,vy,vn=[v[good].cpu().numpy() for v in [vx,vy,vn]]
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,args.max_steps,eta_min=.00003)
    best=np.inf;best_state=None;best_step=0;stale=0;history=[];started=time.monotonic()
    accepted=updates=epoch_accepted=0;epoch_loss=0.
    for step in range(1,args.max_steps+1):
        x,y,n=training.draw(args.batch_size);good=((n>0).sum(1)>=50)&(n.sum(1)>=100)
        count=int(good.sum())
        if count>=2:
            model.train();optimizer.zero_grad(set_to_none=True)
            pred=model(x[good],n[good]);loss=-(y[good]*torch.log(pred.clamp_min(1e-8))).sum(1).mean()
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);optimizer.step();scheduler.step()
            accepted+=count;updates+=1;epoch_accepted+=count;epoch_loss+=float(loss.detach().cpu())*count
        if step%250==0 or step==args.max_steps:
            pred=train.predict(model,vx,vn,device);tv=np.abs(pred-vy).sum(1)/2
            score=float(-(vy*np.log(np.clip(pred,1e-8,1))).sum(1).mean())
            history.append(dict(epoch=(step+249)//250,step=step,optimizer_updates=updates,
                generated_training_mixtures=step*args.batch_size,accepted_training_mixtures=accepted,
                train_loss=epoch_loss/max(1,epoch_accepted),inner_cross_entropy=score,
                inner_median_TV=float(np.median(tv)),inner_mean_TV=float(np.mean(tv)),inner_cases=len(vy),
                learning_rate=float(optimizer.param_groups[0]['lr']),seconds=time.monotonic()-started))
            epoch_accepted=0;epoch_loss=0.
            if score<best-1e-4:
                best=score;best_step=step;stale=0;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            else:stale+=1
            write_tsv(folder/'learning_curve.tsv',history);pd.DataFrame(history).to_csv(folder/'learning_curve.csv',index=False)
            status('training',model=name,epoch=(step+249)//250,maximum_epochs=(args.max_steps+249)//250,
                   accepted_training_mixtures=accepted,inner_median_TV=float(np.median(tv)))
            print(name,'epoch',(step+249)//250,'validation TV',round(float(np.median(tv)),4),'seconds',round(time.monotonic()-started),flush=True)
            if step>=2000 and stale>=12:break
    if best_state is None:raise RuntimeError('No valid training updates')
    model.load_state_dict(best_state);torch.save(best_state,folder/'weights.pt')
    np.savez_compressed(folder/'features.npz',**{k:features[k] for k in ['ix','A','imputation','supported']},classes=np.array(classes))
    write_tsv(folder/'marker_selection.tsv',features['reasons'])
    write_json(receipt,dict(status='complete',completed_at=now(),inputs=identity,weights=stamp(folder/'weights.pt'),feature_file=stamp(folder/'features.npz'),
        classes=classes,best_step=best_step,best_epoch=(best_step+249)//250,steps=step,epochs=(step+249)//250,
        generated_training_mixtures=step*args.batch_size,accepted_training_mixtures=accepted,supervised_profiles=len(fit),inner_validation_profiles=len(inner),
        inner_validation_is_separate_donors_or_studies=True,training_simulation_not_real_mixture_truth=True,seconds=time.monotonic()-started,
        threads=torch.get_num_threads(),peak_process_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        GPU_device=torch.cuda.get_device_name() if device.startswith('cuda') else None,
        GPU_peak_allocated_bytes=torch.cuda.max_memory_allocated() if device.startswith('cuda') else 0,
        GPU_peak_reserved_bytes=torch.cuda.max_memory_reserved() if device.startswith('cuda') else 0))
    return dict(model=model,features=features,classes=classes,folder=folder)


def project(ref,patient,args,support):
    rows=[];external=[];challenge=[]
    for task in ['broad','fine']:
        for method in methods_for_task(task):
            models=[train.load_model(BASE/'models'/f'{task}_{method}_fold-1_seed{20261222+i}',args.device) for i in range(3)]
            classes=models[0]['classes'];predictions=[];coverage=[]
            for m in models:
                ix=m['features']['ix'];n=patient['sites'][:,ix]
                xx=np.where(np.isfinite(patient['X'][:,ix]),patient['X'][:,ix],m['features']['imputation'])
                predictions.append(train.predict(m['model'],xx,n,args.device));coverage.append(((n>0).sum(1),n.sum(1)))
            values=np.stack(predictions);mean=values.mean(0)
            validated={r['cell_type']:r['supported'] for r in support if r['task']==task and r['method']==method}
            for i,sid in enumerate(patient['samples']):
                nr=min(c[0][i] for c in coverage);nc=min(c[1][i] for c in coverage);adequate=nr>=50 and nc>=100
                for k,label in enumerate(classes):
                    rows.append(dict(sample=str(sid),task=task,method=method,cell_type=label,parent=FINE_PARENT.get(label,label),
                        percent=float(mean[i,k]*100) if adequate else None,raw_model_percent=float(mean[i,k]*100),
                        seed_min_percent=float(values[:,i,k].min()*100),seed_max_percent=float(values[:,i,k].max()*100),
                        observed_regions_min=int(nr),observed_CpGs_min=int(nc),supported=validated.get(label,False),
                        status='exploratory_normal_reference_allocation' if adequate else 'insufficient_observed_evidence'))
            for role in ['external_sorted_test','leukemia_challenge']:
                ids=np.flatnonzero((ref['role']==role)&((ref[task]!='') if role=='external_sorted_test' else True))
                if not len(ids):continue
                outputs=[];coverage=[]
                for m in models:
                    X=ref['beta'][ids][:,m['features']['ix']];n=np.isfinite(X).astype(np.int32)
                    outputs.append(train.predict(m['model'],np.where(n>0,X,m['features']['imputation']),n,args.device))
                    coverage.append(n.sum(1))
                mean=np.stack(outputs).mean(0);observed=np.stack(coverage).min(0)
                for i,ri in enumerate(ids):
                    if role=='external_sorted_test':
                        truth=str(ref[task][ri]);valid=truth in classes and observed[i]>=50
                        external.append(dict(sample=str(ref['id'][ri]),study=str(ref['study'][ri]),task=task,method=method,
                            seed='three_seed_mean',truth=truth,evaluable=bool(valid),total_variation=1-float(mean[i,classes.index(truth)]) if valid else 1.,
                            predicted_class=classes[int(mean[i].argmax())] if valid else 'Not assessable',observed_regions=int(observed[i]),
                            independent_study=True,platform='450k array; binary coverage mask; not ONT validation'))
                    else:
                        for k,label in enumerate(classes):challenge.append(dict(sample=str(ref['id'][ri]),study=str(ref['study'][ri]),task=task,
                            method=method,cell_type=label,percent=float(mean[i,k]*100),observed_regions=int(observed[i]),phenotype=str(ref['fine'][ri]),
                            donor_group=str(ref['group'][ri]),interpretation='AML sorted-state normal-reference allocation; no blast-fraction truth'))
    write_tsv(BASE/'source_data/patient_candidates.tsv',rows);write_tsv(BASE/'source_data/external_sorted_test.tsv',external)
    write_tsv(BASE/'source_data/leukemia_challenge.tsv',challenge)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',default='cuda:0');p.add_argument('--threads',type=int,default=4)
    p.add_argument('--max-steps',type=int,default=15000);p.add_argument('--batch-size',type=int,default=128)
    p.add_argument('--mixtures',type=int,default=48);p.add_argument('--stage',choices=['all','preflight','evaluate'],default='all')
    a=p.parse_args();initialize();torch.set_num_threads(a.threads)
    if min(a.threads,a.batch_size,a.mixtures)<1 or a.max_steps<250:p.error('Invalid resource or training settings')
    if a.device.startswith('cuda'):
        if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
        free,total=torch.cuda.mem_get_info()
        if free<8*1024**3:raise RuntimeError('At least 8 GiB free GPU memory required')
        torch.cuda.set_per_process_memory_fraction(.33)
    preparation=json.loads((BASE/'provenance/references.json').read_text())
    verify(preparation['script']);verify(preparation['common'])
    for item in preparation['outputs']:verify(item)
    ref=load_npz(BASE/'inputs/references.npz');ref['fold']=ref['fold'].astype(int);patient=load_npz(BASE/'inputs/patients.npz');configure(patient)
    policy=json.loads((FROZEN/'inputs/policy.json').read_text())
    policy.update(created_at=preparation['completed_at'],created_before_new_model_fits=True,model_identity='Custom MEnet-inspired regressors trained from scratch',
        added_training_studies=['GSE104405','GSE206842'],training_profiles=180,heldout_reference_validation='Study/donor blocks retained; GSE35069 and AML challenge excluded from training',
        paired_previous_model_comparison=True,selection_and_simulation_script=stamp(__file__),experiment_common=stamp(Path(__file__).with_name('retraining_common.py')),
        transductive_coverage_use='Twelve clinical coverage masks, with no diagnoses or methylation values, rank feature observability; no claim of wholly external clinical validation')
    policy['feature_selection']=dict(within_parent=True,min_contrast=.15,per_pair=PER_PAIR,max_total_selected=MAXIMUM,min_training_profile_presence_per_contrast=.10,
        ranking='effect * sqrt(training reference observation fractions) * sqrt(mean patient-mask presence + .01); within-parent priority 1.25')
    policy['training'].update(max_steps=a.max_steps,batch_size=a.batch_size,threads=a.threads,device=a.device,epoch_definition='250 generated minibatches; not passes through a finite real-sample dataset',strategies=methods_for_task('fine'),
        reference_pooling='Mean of available values from three sampled fitting profiles within each class; no unobserved reference beta filled',
        label_independent_reference_missingness=True)
    policy['molecule_comparison']['reuse']='Verified original fits; same native reads and per-CpG atlas. Not newly fitted and not a trained feature of the neural classifier.'
    policy_path=BASE/'inputs/policy.json'
    if policy_path.exists() and json.loads(policy_path.read_text())!=policy:raise ValueError('Frozen rerun policy changed; use a new experiment directory')
    write_json(policy_path,policy)
    checks=[]
    for task in ['broad','fine']:
        labels=ref[task];classes=sorted(set(labels[(ref['role']=='train')&(labels!='')]))
        for fold in range(3):
            outer,test=train.groups_for(ref,labels,fold);fit,inner=train.inner_groups(ref,labels,outer,20261122+fold)
            features=select_features(ref,labels,classes,fit,hierarchical=task=='fine')
            sim=CoverageRobustSimulator(ref,patient,labels,classes,fit,features,20261122+fold,a.device,True)
            x,y,n=sim.draw(256);good=((n>0).sum(1)>=50)&(n.sum(1)>=100)
            if good.sum()<8:raise ValueError('Insufficient training evidence after label-independent masks')
            checks.append(dict(task=task,fold=fold,features=len(features['ix']),evaluable_training_mixtures=int(good.sum()),attempted=256))
            del sim,x,y,n
    write_tsv(BASE/'source_data/training_preflight.tsv',checks);print(pd.DataFrame(checks).to_string(index=False),flush=True)
    if a.stage=='preflight':return
    retain_celfie()
    if a.stage=='all':
        for task in ['broad','fine']:
            methods=methods_for_task(task)
            for fold in [0,1,2,-1]:
                seeds=[20261122+fold] if fold>=0 else [20261222,20261223,20261224]
                for method in methods:
                    for seed in seeds:
                        result=fit_model(ref,patient,task,method,fold,seed,a);del result
                        if a.device.startswith('cuda'):torch.cuda.empty_cache()
    summaries,support=evaluate(ref,patient,a);project(ref,patient,a,support)
    write_json(BASE/'provenance/model_assessment.json',dict(status='complete',completed_at=now(),script=stamp(__file__),
        policy=stamp(policy_path),inputs=[stamp(BASE/'inputs/references.npz'),stamp(BASE/'inputs/patients.npz')],
        methods=summaries,figures_changed=False,clinical_truth_available=False))
    report=module('13_summarize_refined_models.py','retraining_report');report.BASE=BASE;report.report()
    path=BASE/'assessment_summary.txt'
    text=path.read_text().replace('UNTOUCHED SORTED-CELL STUDY','TRAINING-EXCLUDED SORTED-CELL STUDY (REPEATED EVALUATION)')
    text+='\nPAIRED COMPARISON WITH PREVIOUS MODELS\n'+pd.read_csv(BASE/'source_data/previous_vs_retrained.tsv',sep='\t').to_string(index=False)+'\n'
    text+='\nCelFiE-ISH values are verified reuse of the completed native-read fits, not newly fitted values. It is a separate read-pattern comparator, not an input to the neural model.\n'
    path.write_text(text)
    decision=json.loads((BASE/'publication_decision.json').read_text());decision['source_report']=stamp(path)
    decision['reference_level_performance_only']=True;write_json(BASE/'publication_decision.json',decision)
    extra=module('18_summarize_retraining.py','retraining_diagnostics');extra.summarize()
    status('complete',models=30,training_profiles=180,training_studies=7,figure4_changed=False,report=str(path))

if __name__=='__main__':main()
