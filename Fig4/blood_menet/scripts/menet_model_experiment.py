"""MEnet-inspired sparse-mixture experiments, isolated from publication rendering."""
import collections, gc, hashlib, json, math, time
from pathlib import Path
import numpy as np
import torch
from refined_common import ROOT, FINE_PARENT, load_npz, stamp, verify, write_json, write_tsv, now
from retraining_common import module
API=module('11_train_refined_models.py','menet_frozen_network_api')
MARKERS=module('16_train_coverage_robust.py','menet_marker_api')
INCUMBENT=ROOT/'blood_menet/retrained_20261123'
STRATEGIES=['coverage_flat','coverage_hierarchy','value_only']


def eligible(ref):
    return np.isin(ref['role'],['train','auxiliary_fine_reference'])&(ref['fine']!='')


def fold_groups(ref,fold,seed):
    fitting=eligible(ref)
    outer=np.flatnonzero(fitting & ((ref['fold'].astype(int)!=fold) if fold>=0 else True))
    test=np.flatnonzero((ref['role']=='train')&(ref['fine']!='')&(ref['fold'].astype(int)==fold)) if fold>=0 else np.array([],int)
    train,inner=API.inner_groups(ref,ref['fine'],outer,seed)
    for a,b in [(train,inner),(outer,test)]:
        if set(ref['group'][a])&set(ref['group'][b]):raise ValueError('Donor/study overlap across partitions')
    if np.isin(ref['role'][outer],['unseen_donor_check','external_sorted_test','leukemia_challenge']).any():
        raise ValueError('Reserved challenge entered fitting')
    return outer,train,inner,test


def marker_set(ref,patient,classes,groups,maximum):
    MARKERS.MAXIMUM=maximum;MARKERS.SITE_WEIGHT=(patient['sites']>0).mean(0).astype(np.float32)
    return MARKERS.select_features(ref,ref['fine'],classes,groups,hierarchical=True,maximum=maximum)


class SparseSimulator(API.Simulator):
    """Reference missingness is sampled independently of the nonzero mixture labels."""
    def draw(self,n,sample=None):
        weights=API.mixture_weights(self.rng,n,self.available,len(self.classes))
        w=torch.as_tensor(weights,device=self.device)
        beta=torch.zeros((n,len(self.ix)),device=self.device);valid=torch.ones_like(beta,dtype=torch.bool)
        for k in self.available:
            ids,p=self.pools[k]
            chosen=self.rng.choice(ids,(n,3 if self.training else 1),p=p)
            values=self.Bt[chosen];observed=self.validt[chosen];den=observed.sum(1)
            pooled=values.sum(1)/den.clamp_min(1)
            beta+=w[:,k,None]*pooled
            valid &= den>0  # also for absent states: no label encoded through missingness
        pi=self.rng.integers(len(self.n),size=n) if sample is None else np.full(n,sample)
        counts=self.nt[pi].clone();counts[~valid]=0
        if self.training:
            retention=.35+.65*torch.rand((n,1),generator=self.generator,device=self.device)
            counts=torch.binomial(counts,retention.expand_as(counts),generator=self.generator)
            beta=(beta+.01*torch.randn(beta.shape,generator=self.generator,device=self.device)).clamp(0,1)
        m=torch.binomial(counts,beta.clamp(0,1),generator=self.generator)
        return torch.where(counts>0,m/counts.clamp_min(1),self.it),w,counts


def good_mask(n):return ((n>0).sum(1)>=50)&(n.sum(1)>=100)


def simulate(ref,patient,classes,groups,features,seed,replicates):
    sim=SparseSimulator(ref,patient,ref['fine'],classes,groups,features,seed,'cpu',False)
    x=[];y=[];n=[];sample=[]
    for i,sid in enumerate(patient['samples']):
        xx,yy,nn=[v.numpy() for v in sim.draw(replicates,i)]
        x.append(xx);y.append(yy);n.append(nn);sample.extend([str(sid)]*replicates)
    return dict(x=np.concatenate(x),y=np.concatenate(y),n=np.concatenate(n),sample=np.array(sample))


def fit(ref,patient,classes,groups,features,method,name,args,seed,validation=None,epochs=None):
    folder=args.output/'models'/name;folder.mkdir(parents=True,exist_ok=True)
    receipt=folder/'training.json';maximum=epochs or args.epochs
    signature=hashlib.sha256(json.dumps(dict(run=args.identity,name=name,groups=list(map(int,groups)),
        method=method,seed=seed,epochs=maximum,ix=features['ix'].tolist()),sort_keys=True).encode()).hexdigest()
    torch.manual_seed(seed)
    model=API.CompositionNet(len(features['ix']),classes,method).to(args.device)
    if receipt.exists():
        old=json.loads(receipt.read_text())
        if old['identity']!=signature:raise ValueError('Changed completed fit: '+name)
        verify(old['weights']);verify(old['features']);verify(old['epoch_log'])
        model.load_state_dict(torch.load(folder/'weights.pt',map_location=args.device,weights_only=True))
        print('[resume] Reusing completed '+name,flush=True);return model,old
    simulator=SparseSimulator(ref,patient,ref['fine'],classes,groups,features,seed,args.device,True)
    if validation is not None:
        good=good_mask(validation['n'])&~np.any((validation['y']>0)&~features['supported'],axis=1)
        if good.sum()<8:raise ValueError('Fewer than 8 evaluable inner-validation mixtures: '+name)
        validation={k:v[good] for k,v in validation.items()}
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
    best=float('inf');best_epoch=0;best_state=None;stale=0;history=[];start=time.monotonic()
    for epoch in range(1,maximum+1):
        loss_sum=0.;accepted=0;updates=0
        for step in range(1,args.steps_per_epoch+1):
            x,y,n=simulator.draw(args.batch_size);good=good_mask(n);count=int(good.sum())
            if count>=2:
                model.train();optimizer.zero_grad(set_to_none=True)
                pred=model(x[good],n[good]);loss=-(y[good]*pred.clamp_min(1e-8).log()).sum(1).mean()
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);optimizer.step()
                loss_sum+=float(loss.detach().cpu())*count;accepted+=count;updates+=1
            if step==1 or step==args.steps_per_epoch or step%args.log_every==0:
                print(f'[{name}] epoch {epoch}/{maximum}, batch {step}/{args.steps_per_epoch}, accepted mixtures {accepted:,}',flush=True)
        if updates==0:raise ValueError('No training observations passed coverage thresholds: '+name)
        if validation is not None:
            pred=API.predict(model,validation['x'],validation['n'],args.device)
            score=float(-(validation['y']*np.log(np.clip(pred,1e-8,1))).sum(1).mean())
            tv=float((np.abs(pred-validation['y']).sum(1)/2).mean())
        else:score=loss_sum/accepted;tv=None
        if validation is None or score<best-1e-4:
            best=score;best_epoch=epoch;stale=0;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else:stale+=1
        elapsed=time.monotonic()-start;eta=elapsed/epoch*(maximum-epoch)
        row=dict(epoch=epoch,train_cross_entropy=loss_sum/accepted,validation_cross_entropy=score if validation is not None else None,
            validation_mean_TV=tv,accepted_mixtures=accepted,optimizer_updates=updates,seconds=elapsed)
        history.append(row);write_tsv(folder/'epochs.tsv',history)
        write_json(args.output/'status.json',dict(stage='training',updated_at=now(),model=name,epoch=epoch,epoch_budget=maximum,
            completed_fits=len(list((args.output/'models').glob('*/training.json'))),planned_fits=3*len(args.strategies)+args.final_seeds,
            current_fit_budget_ETA_seconds=eta,ETA_scope='Observed epoch rate times remaining configured epoch budget; early stopping may finish sooner',
            device=args.device,threads=args.threads))
        score_label=f'{100*tv:.2f} pp validation error' if tv is not None else 'fixed-epoch final fit'
        print(f'[{name}] epoch {epoch}: {score_label}; {elapsed:.0f}s elapsed; remaining epoch-budget estimate {eta/60:.1f} min',flush=True)
        if validation is not None and epoch>=args.minimum_epochs and stale>=args.patience:break
    if best_state is None:raise ValueError('No learned model state')
    model.load_state_dict(best_state);torch.save(best_state,folder/'weights.pt')
    np.savez_compressed(folder/'features.npz',**{k:features[k] for k in ['ix','A','imputation','supported']},classes=np.array(classes))
    write_tsv(folder/'marker_selection.tsv',features['reasons'])
    result=dict(identity=signature,completed_at=now(),method=method,seed=seed,best_epoch=best_epoch,epochs=len(history),
        best_validation_cross_entropy=best if validation is not None else None,
        best_validation_mean_TV=history[best_epoch-1]['validation_mean_TV'],
        fitting_profiles=len(groups),fitting_groups=sorted(set(ref['group'][groups])),
        weights=stamp(folder/'weights.pt'),features=stamp(folder/'features.npz'),epoch_log=stamp(folder/'epochs.tsv'),
        seconds=time.monotonic()-start,clinical_accuracy_validated=False)
    write_json(receipt,result);return model,result


def evaluate_predictions(rows,cells,confusion,method,fold,pred,truth,n,samples,supported):
    enough=good_mask(n);represented=~np.any((truth>1e-8)&~supported,axis=1)
    for i in range(len(truth)):
        finite=np.isfinite(pred[i]).all();valid=bool(enough[i] and represented[i] and finite)
        reason='' if valid else 'insufficient_coverage' if not enough[i] else 'unrepresented_true_class' if not represented[i] else 'numerical_failure'
        error=float(np.abs(pred[i]-truth[i]).sum()/2) if valid else 1.
        key=dict(method=method,fold=fold,case=i,coverage_sample=str(samples[i]))
        rows.append(dict(**key,evaluable=valid,reason=reason,total_variation=error,observed_regions=int((n[i]>0).sum()),observed_CpGs=int(n[i].sum())))
        for j,c in enumerate(evaluate_predictions.classes):
            cells.append(dict(**key,cell_type=c,true_fraction=float(truth[i,j]),predicted_fraction=float(pred[i,j]) if finite else None,evaluable=valid))
        if truth[i].max()>1-1e-6:
            confusion.append(dict(**key,truth=evaluate_predictions.classes[int(truth[i].argmax())],
                 prediction=evaluate_predictions.classes[int(pred[i].argmax())] if valid else 'Unresolved',
                 scope='Pure simulated held-out-reference profiles; not patient cell labels'))


def nnls_predictions(features,x,n):
    pred=np.full((len(x),features['A'].shape[1]),np.nan)
    for i in range(len(x)):
        if len(x)>50 and (i==0 or i%50==0):print(f'[NNLS] Fitting mixture {i+1}/{len(x)}',flush=True)
        value=API.baseline(features['A'][:,features['supported']],x[i],n[i])
        if value is not None:pred[i]=0;pred[i,features['supported']]=value
    return pred


def run(args,ref,patient,incumbent=INCUMBENT):
    classes=sorted(set(ref['fine'][eligible(ref)]));evaluate_predictions.classes=classes
    rows=[];cells=[];confusion=[];selections=[]
    for fold in range(3):
        print(f'[markers] Selecting fitting-only markers for fold {fold+1}/3',flush=True)
        outer,train,inner,test=fold_groups(ref,fold,args.seed+fold)
        if not len(test):raise ValueError('Missing held-out fold '+str(fold))
        features=marker_set(ref,patient,classes,train,args.max_features)
        print(f'[markers] {len(features["ix"]):,} regions; {len(train)} fitting, {len(inner)} inner-validation, {len(test)} held-out profiles',flush=True)
        write_json(args.output/'provenance'/f'fold{fold}.json',dict(fitting_groups=sorted(set(ref['group'][train])),
            inner_groups=sorted(set(ref['group'][inner])),test_groups=sorted(set(ref['group'][test])),
            feature_selection_uses_test_profiles=False,patient_diagnoses_used=False,
            clinical_coverage_masks_used_for_observability=True,features=len(features['ix'])))
        val=simulate(ref,patient,classes,inner,features,args.seed+10000+fold,args.validation_mixtures)
        models={}
        for method in args.strategies:
            model,receipt=fit(ref,patient,classes,train,features,method,f'fold{fold}_{method}',args,args.seed+fold,validation=val)
            models[method]=model;selections.append(dict(fold=fold,method=method,best_epoch=receipt['best_epoch'],inner_mean_TV=receipt['best_validation_mean_TV']))
        old=API.load_model(Path(incumbent)/'models'/f'fine_coverage_flat_fold{fold}_seed{20261122+fold}',args.device)
        if old['classes']!=classes:raise ValueError('Incumbent taxonomy differs')
        used=set(old['receipt']['inputs']['train_groups'])|set(old['receipt']['inputs']['validation_groups'])
        if set(ref['group'][test])&used:raise ValueError('Incumbent used a test donor')
        union=np.unique(np.concatenate([features['ix'],old['features']['ix']]))
        imputation=np.nanmean(API.node_means(ref,ref['fine'],classes,train)[union],axis=1)
        shared=dict(ix=union,imputation=np.where(np.isfinite(imputation),imputation,.5).astype(np.float32))
        data=simulate(ref,patient,classes,test,shared,args.seed+20000+fold,args.mixtures)
        np.savez_compressed(args.output/'cache'/f'heldout_fold{fold}.npz',**data,feature_ix=union,classes=np.array(classes))
        lookup={int(v):i for i,v in enumerate(union)}
        for method,model in [*models.items(),('NNLS',None),('current_MEnet_inspired',old['model'])]:
            print(f'[evaluation] Fold {fold+1}/3: {method}, {len(data["x"]):,} held-out mixtures',flush=True)
            f=old['features'] if method=='current_MEnet_inspired' else features
            sub=np.array([lookup[int(v)] for v in f['ix']]);n=data['n'][:,sub].copy()
            if method=='NNLS':n[:,~np.isfinite(f['A'][:,f['supported']]).all(1)]=0
            x=np.where(n>0,data['x'][:,sub],f['imputation'])
            pred=nnls_predictions(f,x,n) if model is None else API.predict(model,x,n,args.device)
            evaluate_predictions(rows,cells,confusion,method,fold,pred,data['y'],n,data['sample'],f['supported'])
        for name,values in [('heldout_mixtures',rows),('heldout_cell_types',cells),('pure_reference_confusion',confusion),('model_selection',selections)]:
            write_tsv(args.output/'source_data'/(name+'.tsv'),values)
        del models,old,val,data;gc.collect()
        if args.device.startswith('cuda'):torch.cuda.empty_cache()
        print(f'[evaluation] Fold {fold+1}/3 completed on identical held-out observations for all methods',flush=True)
    scores={m:float(np.mean([r['inner_mean_TV'] for r in selections if r['method']==m])) for m in args.strategies}
    chosen=min(scores,key=scores.get);epochs=max(1,int(np.median([r['best_epoch'] for r in selections if r['method']==chosen])))
    write_json(args.output/'provenance/model_selection.json',dict(strategy=chosen,epochs=epochs,inner_scores=scores,
        selection='Mean inner-validation error only; no held-out or patient-label selection'))
    groups=np.flatnonzero(eligible(ref));features=marker_set(ref,patient,classes,groups,args.max_features)
    n=patient['sites'][:,features['ix']].astype(np.float32)
    x=np.where(n>0,patient['X'][:,features['ix']],features['imputation']).astype(np.float32)
    predictions=[]
    for i in range(args.final_seeds):
        model,receipt=fit(ref,patient,classes,groups,features,chosen,'final_seed'+str(i),args,args.seed+30000+i,epochs=epochs)
        predictions.append(API.predict(model,x,n,args.device));del model
    mean=np.mean(predictions,axis=0);low=np.min(predictions,axis=0);high=np.max(predictions,axis=0);static=nnls_predictions(features,x,n)
    projected=[]
    for i,sid in enumerate(patient['samples']):
        for j,c in enumerate(classes):
            adequate=bool(good_mask(n)[i])
            projected.append(dict(sample=str(sid),cell_type=c,parent=FINE_PARENT[c],method=chosen,
                fraction=float(mean[i,j]) if adequate else None,seed_min=float(low[i,j]) if adequate else None,
                seed_max=float(high[i,j]) if adequate else None,matched_NNLS=float(static[i,j]) if adequate and np.isfinite(static[i,j]) else None,
                observed_regions=int((n[i]>0).sum()),observed_CpGs=int(n[i].sum()),
                estimate_status='exploratory_normal_reference_allocation' if adequate else 'insufficient_observed_evidence',
                seed_range_is_confidence_interval=False,clinical_fraction_validated=False))
    write_tsv(args.output/'source_data/patient_projections.tsv',projected)
    # Additional reserved donors are assessed after architecture/epoch selection.
    reserved=np.flatnonzero((ref['role']=='unseen_donor_check')&np.isin(ref['fine'],classes))
    reserved_rows=[]
    if len(reserved):
        fitted=[]
        for i in range(args.final_seeds):
            m=API.CompositionNet(len(features['ix']),classes,chosen).to(args.device)
            m.load_state_dict(torch.load(args.output/'models'/('final_seed'+str(i))/'weights.pt',weights_only=True,map_location=args.device));fitted.append(m)
        for j,ri in enumerate(reserved):
            beta=ref['beta'][ri,features['ix']];nn=patient['sites'][j%len(patient['samples']),features['ix']].astype(np.float32).copy()
            nn[~np.isfinite(beta)]=0;rng=np.random.default_rng(args.seed+40000+j)
            xx=np.where(nn>0,rng.binomial(nn.astype(int),np.clip(np.nan_to_num(beta),0,1))/np.maximum(nn,1),features['imputation'])[None,:]
            estimate=np.mean([API.predict(m,xx,nn[None,:],args.device)[0] for m in fitted],axis=0)
            valid=bool(good_mask(nn[None,:])[0]);truth=str(ref['fine'][ri])
            reserved_rows.append(dict(sample=str(ref['id'][ri]),donor_group=str(ref['group'][ri]),study=str(ref['study'][ri]),truth=truth,
                predicted_class=classes[int(estimate.argmax())] if valid else 'Unresolved',evaluable=valid,
                total_variation=1-float(estimate[classes.index(truth)]) if valid else 1.,
                scope='Reserved within-study donors with simulated sparse coverage; not clinical accuracy'))
        write_tsv(args.output/'source_data/reserved_donor_check.tsv',reserved_rows)
    write_json(args.output/'fit_complete.json',dict(completed_at=now(),selected_strategy=chosen,final_epochs=epochs,
        fitting_profiles=len(groups),fitting_studies=sorted(set(ref['study'][groups])),final_seeds=args.final_seeds,
        clinical_accuracy_validated=False,figure4_changed=False))
    return report(args.output)


def report(out):
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    out=Path(out);mix=pd.read_csv(out/'source_data/heldout_mixtures.tsv',sep='\t');cells=pd.read_csv(out/'source_data/heldout_cell_types.tsv',sep='\t')
    selected=json.loads((out/'provenance/model_selection.json').read_text())['strategy']
    summaries=[];support=[]
    for method,g in mix.groupby('method'):
        summaries.append(dict(method=method,attempts=len(g),evaluable=int(g.evaluable.sum()),
            median_TV_pp=float(100*g.total_variation.median()),mean_TV_pp=float(100*g.total_variation.mean()),
            failures_count_as_100pp=True,clinical_validation=False))
    for (method,cell),g in cells.groupby(['method','cell_type']):
        pos=g[g.evaluable&(g.true_fraction>0)];neg=g[g.evaluable&(g.true_fraction==0)]
        mae=float((pos.predicted_fraction-pos.true_fraction).abs().mean()) if len(pos) else None
        fp=float((neg.predicted_fraction>.05).mean()) if len(neg) else None
        support.append(dict(method=method,cell_type=cell,positive_cases=len(pos),positive_folds=int(pos.fold.nunique()),
            positive_MAE=mae,false_positive_rate=fp,supported=bool(len(pos)>=30 and pos.fold.nunique()>=2 and mae is not None and mae<=.1 and fp is not None and fp<=.1)))
    write_tsv(out/'source_data/method_comparison.tsv',summaries);write_tsv(out/'source_data/class_support.tsv',support)
    patients=pd.read_csv(out/'source_data/patient_projections.tsv',sep='\t')
    supported_map={r['cell_type']:r['supported'] for r in support if r['method']==selected}
    patients['supported_in_reference_benchmark']=patients.cell_type.map(supported_map).fillna(False)
    patients.to_csv(out/'source_data/patient_projections.tsv',sep='\t',index=False)
    epoch_tables=[]
    for folder in sorted((out/'models').iterdir()):
        if (folder/'epochs.tsv').exists():
            h=pd.read_csv(folder/'epochs.tsv',sep='\t');h.insert(0,'model',folder.name);epoch_tables.append(h)
    if epoch_tables:pd.concat(epoch_tables,ignore_index=True).to_csv(out/'source_data/training_epochs.csv',index=False)
    index={r['method']:r for r in summaries};a=index[selected];b=index['current_MEnet_inspired']
    states=[r['cell_type'] for r in support if r['method']==selected and r['supported']]
    previous=[r['cell_type'] for r in support if r['method']=='current_MEnet_inspired' and r['supported']]
    decision=dict(selected_strategy=selected,selected_by='inner-validation error',
        candidate_mean_TV_pp=a['mean_TV_pp'],incumbent_mean_TV_pp=b['mean_TV_pp'],
        candidate_median_TV_pp=a['median_TV_pp'],incumbent_median_TV_pp=b['median_TV_pp'],
        supported_states=states,incumbent_supported_states=previous,
        candidate_for_review=bool(a['mean_TV_pp']<b['mean_TV_pp'] and a['median_TV_pp']<b['median_TV_pp'] and len(states)>len(previous) and a['evaluable']>=b['evaluable']),
        automatic_publication=False,clinical_accuracy_validated=False,
        interpretation='Previously examined study/donor folds and synthetic mixtures; improvement requires independent validation')
    write_json(out/'comparison.json',decision)
    with PdfPages(out/'figures/Training_comparison.pdf') as pdf:
        fig,ax=plt.subplots(figsize=(10,5));ss=sorted(summaries,key=lambda r:r['mean_TV_pp']);ax.barh([r['method'] for r in ss],[r['mean_TV_pp'] for r in ss],color='#2876A8');ax.invert_yaxis()
        ax.set_xlabel('Mean mixture error (percentage points; failures = 100)');ax.set_title('Held-out reference comparison',fontweight='bold');fig.tight_layout();pdf.savefig(fig);plt.close(fig)
        for folder in sorted((out/'models').iterdir()):
            if not (folder/'epochs.tsv').exists():continue
            h=pd.read_csv(folder/'epochs.tsv',sep='\t');fig,axes=plt.subplots(1,2,figsize=(10,4))
            axes[0].plot(h.epoch,h.train_cross_entropy,label='Training')
            if h.validation_cross_entropy.notna().any():axes[0].plot(h.epoch,h.validation_cross_entropy,label='Inner validation')
            axes[0].legend();axes[0].set_ylabel('Cross-entropy');axes[1].plot(h.epoch,h.validation_mean_TV*100,color='#CF5D36');axes[1].set_ylabel('Inner mean mixture error (pp)')
            for ax in axes:ax.set_xlabel('Epoch')
            fig.suptitle(folder.name,fontweight='bold');fig.tight_layout();pdf.savefig(fig);plt.close(fig)
        table=pd.read_csv(out/'source_data/pure_reference_confusion.tsv',sep='\t')
        labels=sorted(cells.cell_type.unique());pred_labels=labels+['Unresolved']
        for method,g in table.groupby('method'):
            cm=pd.crosstab(g.truth,g.prediction).reindex(index=labels,columns=pred_labels,fill_value=0)
            fig,ax=plt.subplots(figsize=(12,10));im=ax.imshow(cm.values,cmap='Blues');fig.colorbar(im,ax=ax,label='Pure reference simulations')
            ax.set_xticks(range(len(pred_labels)),pred_labels,rotation=70,ha='right');ax.set_yticks(range(len(labels)),labels)
            for i in range(len(labels)):
                for j in range(len(pred_labels)):
                    if cm.iloc[i,j]:ax.text(j,i,str(cm.iloc[i,j]),ha='center',va='center',fontsize=8,color='white' if cm.iloc[i,j]>cm.values.max()/2 else 'black')
            ax.set_xlabel('Predicted reference');ax.set_ylabel('True reference');ax.set_title(method+' · pure simulated references',fontweight='bold');fig.tight_layout();pdf.savefig(fig);plt.close(fig)
    lines=['MEnet-inspired retraining comparison',json.dumps(decision,indent=2),
        'Epochs are batches of synthetic sparse mixtures, not repeated measurements of real mixture truth.',
        'Fine weights are conditional normal-reference allocations. The present taxonomy cannot estimate malignant fractions or MRD.',
        'No Figure 4 files were changed. Review per-class support and false detections before using a candidate.']
    (out/'assessment_summary.txt').write_text('\n\n'.join(lines)+'\n')
    (out/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>MEnet-inspired retraining</title><h1>MEnet-inspired retraining</h1><p><a href="figures/Training_comparison.pdf">Epoch curves, model comparisons and confusion matrices</a></p><p><a href="assessment_summary.txt">Assessment</a> · <a href="source_data/method_comparison.tsv">Method results</a> · <a href="source_data/class_support.tsv">Fine-cell support</a> · <a href="source_data/patient_projections.tsv">Exploratory patient projections</a></p>')
    write_json(out/'report_complete.json',dict(completed_at=now(),comparison=stamp(out/'comparison.json'),report=stamp(out/'figures/Training_comparison.pdf'),figure4_changed=False))
    return decision
