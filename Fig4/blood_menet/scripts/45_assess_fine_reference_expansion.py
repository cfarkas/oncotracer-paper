#!/usr/bin/env python3
"""Matched fine-state comparison and previously unused donor checks.

The new donor check is within the added study. It is not native-ONT clinical
validation. Simulated repetitions are never counted as independent donors.
"""
import argparse,gc,json,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from retraining_common import *
RUN=module('44_train_fine_reference_expansion.py','assess_fine_expansion')
API=RUN.API
DEFAULT=RUN.DEFAULT
OLD=ROOT/'blood_menet/hybrid_20261124'
PREVIOUS=ROOT/'blood_menet/retrained_20261125'
KEY=['task','fold','coverage_sample','replicate']
NAMES={'neural_weighting_NNLS':'Previous neural NNLS','previous_absence_penalty':'Previous loss refinement',
       'added_reference':'Added sorted-cell references','absence_penalty':'Added references + absence penalty',
       'updated_static_QP':'Added references, static weights'}
COLORS={'neural_weighting_NNLS':'#2876A8','previous_absence_penalty':'#8C65AB','added_reference':'#DE683F',
        'absence_penalty':'#28937F','updated_static_QP':'#808080'}

def read_comparison(out):
    frames=[];cells=[]
    for p,tag in [(OLD,None),(PREVIOUS,'previous_absence_penalty'),(out,'new')]:
        stem='' if p==OLD else 'fine_'
        a=pd.read_csv(p/'source_data'/f'{stem}heldout_mixtures.tsv',sep='\t')
        b=pd.read_csv(p/'source_data'/f'{stem}heldout_cell_types.tsv',sep='\t')
        a=a[a.task=='fine'];b=b[b.task=='fine']
        if tag is None:a=a[a.method=='neural_weighting_NNLS'];b=b[b.method=='neural_weighting_NNLS']
        elif tag!='new':
            a=a[a.method=='absence_penalty'].copy();b=b[b.method=='absence_penalty'].copy()
            a['method']=tag;b['method']=tag
        frames.append(a);cells.append(b)
    df=pd.concat(frames,ignore_index=True);cell=pd.concat(cells,ignore_index=True)
    if df.duplicated(KEY+['method']).any() or cell.duplicated(KEY+['method','cell_type']).any():raise ValueError('Duplicated evaluations')
    truth=cell[cell.method=='neural_weighting_NNLS'][KEY+['cell_type','true_fraction']]
    base=df[df.method=='neural_weighting_NNLS'];summaries=[];pairs=[];perclass=[]
    for method,g in df.groupby('method'):
        merged=g.merge(base,on=KEY,validate='one_to_one',suffixes=('_new','_old'))
        if len(merged)!=1728 or len(g)!=1728 or len(base)!=1728:raise ValueError('Frozen denominator differs')
        cg=cell[cell.method==method]
        t=cg.merge(truth,on=KEY+['cell_type'],validate='one_to_one',suffixes=('_new','_old'))
        if len(t)!=len(cg) or not np.allclose(t.true_fraction_new,t.true_fraction_old,atol=0,rtol=0):raise ValueError('Changed truth')
        ev=cg[cg.evaluable];mass=ev.groupby(KEY).predicted_fraction.sum()
        if not np.allclose(mass,1,atol=1e-5):raise ValueError('Unnormalized predictions')
        summaries.append(dict(method=method,attempts=len(g),evaluable=int(g.evaluable.sum()),median_TV_pp=float(g.total_variation.median()*100),
            mean_TV_pp=float(g.total_variation.mean()*100),p90_TV_pp=float(g.total_variation.quantile(.9)*100),
            missing_reference_class=int((g.reason=='heldout_class_missing_in_training').sum()),
            inadequate_evidence=int((g.reason=='insufficient_observed_evidence').sum()),numerical_failures=int((g.reason=='numerical_failure').sum())))
        for fold,h in merged.groupby('fold'):
            both=h.evaluable_new&h.evaluable_old
            pairs.append(dict(method=method,fold=int(fold),attempts=len(h),both_evaluable=int(both.sum()),
                mean_error_reduction_pp=float((h.total_variation_old-h.total_variation_new).mean()*100),
                both_evaluable_error_reduction_pp=float((h.loc[both,'total_variation_old']-h.loc[both,'total_variation_new']).mean()*100)))
        for label,h in cg.groupby('cell_type'):
            pos=h[h.evaluable&(h.true_fraction>0)];neg=h[h.evaluable&(h.true_fraction==0)]
            high=h[h.true_fraction>=.1];high_assess=high[high.evaluable]
            mae=float((pos.predicted_fraction-pos.true_fraction).abs().mean()) if len(pos) else np.nan
            fpr=float((neg.predicted_fraction>.05).mean()) if len(neg) else np.nan
            sensitivity=float((high_assess.predicted_fraction>.05).mean()) if len(high_assess) else np.nan
            perclass.append(dict(method=method,cell_type=label,positive_MAE=mae,false_positive_rate=fpr,conditional_sensitivity=sensitivity,
                detection_rate_all_positive_attempts=float((high.evaluable&(high.predicted_fraction>.05)).mean()) if len(high) else np.nan,
                positive_attempts=len(pos),negative_attempts=len(neg),positive_folds=pos.fold.nunique(),true_ge_10pct_attempts=len(high),
                unassessable_positive_attempts=int((~high.evaluable).sum()),
                supported=bool(len(pos)>=30 and pos.fold.nunique()>=2 and mae<=.10 and fpr<=.10)))
    return df,cell,pd.DataFrame(summaries),pd.DataFrame(pairs),pd.DataFrame(perclass)

def missing_reference_false_positives(out,mixtures,cell):
    """Stress-test false calls without treating an unavailable class as a zero.

    This is an additional diagnostic, not a model-selection or promotion gate.
    Failed whole-mixture assessments may still reveal false calls for a class
    that is available in the fitted reference and truly absent in the mixture.
    """
    availability=[]
    for method,fold in mixtures[['method','fold']].drop_duplicates().itertuples(index=False,name=None):
        if method=='neural_weighting_NNLS':path=OLD/'models'/f'fine_fold{fold}_references.npz'
        elif method=='previous_absence_penalty':path=PREVIOUS/'models'/f'fine_fold{fold}_absence_penalty_references.npz'
        else:path=out/'models'/f'fine_fold{fold}_{method if method!="updated_static_QP" else "added_reference"}_references.npz'
        with np.load(path,allow_pickle=False) as z:
            for label,available in zip(z['classes'],z['supported']):
                availability.append(dict(method=method,fold=fold,cell_type=str(label),reference_available=bool(available)))
    metadata=mixtures[KEY+['method','reason','observed_regions','observed_CpGs','kkt_residual']].copy()
    metadata['enough_coverage']=(metadata.observed_regions>=50)&(metadata.observed_CpGs>=100)
    metadata['valid_solver']=np.isfinite(metadata.kkt_residual)&(metadata.kkt_residual<=2e-5)
    joined=cell.merge(metadata,on=KEY+['method'],validate='many_to_one').merge(pd.DataFrame(availability),on=['method','fold','cell_type'],validate='many_to_one')
    if len(joined)!=len(cell):raise ValueError('Incomplete missing-reference challenge join')
    rows=[]
    for (method,label,fold),g in joined.groupby(['method','cell_type','fold']):
        for scope in ['all_negative_mixtures','mixture_contains_unrepresented_subtype']:
            negative=g[g.true_fraction==0]
            if scope=='mixture_contains_unrepresented_subtype':negative=negative[negative.reason=='heldout_class_missing_in_training']
            eligible=negative.reference_available&negative.enough_coverage&negative.valid_solver&np.isfinite(negative.predicted_fraction)
            tested=negative[eligible]
            rows.append(dict(method=method,cell_type=label,fold=int(fold),scope=scope,negative_attempts=len(negative),
                class_absent_from_reference=int((~negative.reference_available).sum()),tested_negative_attempts=len(tested),
                other_ineligible_attempts=int((negative.reference_available&~eligible).sum()),
                false_positive_calls=int((tested.predicted_fraction>.05).sum())))
    detailed=pd.DataFrame(rows)
    metrics=['negative_attempts','class_absent_from_reference','tested_negative_attempts','other_ineligible_attempts','false_positive_calls']
    total=detailed.groupby(['method','cell_type','scope'],as_index=False)[metrics].sum()
    total['false_positive_rate']=np.divide(total.false_positive_calls,total.tested_negative_attempts,
        out=np.full(len(total),np.nan),where=total.tested_negative_attempts>0)
    return detailed,total


def donor_observations(out,ref,patient):
    cache=out/'inputs/unseen_donor_observations.npz';receipt=out/'provenance/unseen_donor_observations.json'
    if receipt.exists():
        d=json.loads(receipt.read_text());verify(d['cache']);return load_npz(cache)
    old=load_npz(OLD/'models/fine_final_references.npz');classes=old['classes'].tolist()
    part=dict(ix=old['ix'],classes=classes,labels=ref['fine'])
    reserved=np.flatnonzero((ref['role']=='unseen_donor_check')&(ref['fine']!=''))
    fitting=set(ref['group'][ref['role']=='auxiliary_fine_reference'])
    if not len(reserved) or set(ref['group'][reserved])&fitting:raise ValueError('Invalid heldout donor split')
    ds=[];held=sorted(set(ref['group'][reserved]))
    for donor_index,donor in enumerate(held):
        ids=reserved[ref['group'][reserved]==donor]
        data=API.simulated(ref,patient,part,old,ids,2026112500+donor_index,16)
        data['donor']=np.repeat(donor,len(data['x']));data['kind']=np.repeat('mixture',len(data['x']))
        data['reference_sample']=np.repeat('',len(data['x']));ds.append(data)
        # Pure references balance each published subtype across all native coverage masks.
        rng=np.random.default_rng(2026112600+donor_index)
        for ri in ids:
            beta=ref['beta'][ri,old['ix']];good=np.isfinite(beta)
            n=patient['sites'][:,old['ix']].astype(np.int32).copy();n[:,~good]=0
            m=rng.binomial(n,np.broadcast_to(np.nan_to_num(beta,nan=.5),n.shape))
            x=np.divide(m,n,out=np.broadcast_to(API.feature_spec(part,old)['imputation'],n.shape).astype(np.float32).copy(),where=n>0)
            y=np.zeros((len(n),len(classes)),np.float32);y[:,classes.index(str(ref['fine'][ri]))]=1
            ds.append(dict(x=x,n=n,y=y,sample=patient['samples'],replicate=np.zeros(len(n),int),
                donor=np.repeat(donor,len(n)),kind=np.repeat('pure',len(n)),reference_sample=np.repeat(ref['id'][ri],len(n))))
    data={k:np.concatenate([d[k] for d in ds]) for k in ds[0]}
    np.savez_compressed(cache,**data)
    write_json(receipt,dict(created_at=now(),script=stamp(__file__),cache=stamp(cache),reference=stamp(out/'inputs/references.npz'),
        original_features=stamp(OLD/'models/fine_final_references.npz'),donors=held,profiles=len(reserved),attempts=len(data['x']),
        model_selection_already_frozen=stamp(out/'provenance/fine_final_selection.json'),fine_truth_available=True,
        clinical_validation=False,independent_of_augmented_training_study=False,training_or_tuning_used=False))
    return data

def assess_new_donors(out,args):
    ref=load_npz(out/'inputs/references.npz');patient=load_npz(RUN.SOURCE/'inputs/patients.npz')
    data=donor_observations(out,ref,patient);original=load_npz(OLD/'models/fine_final_references.npz')
    index={int(k):i for i,k in enumerate(original['ix'])};rows=[];summaries=[]
    selected=json.loads((out/'provenance/fine_final_selection.json').read_text())['selected_recipe']
    specs=[('neural_weighting_NNLS',OLD/'models/fine_final_neural_weighting',OLD/'models/fine_final_references.npz'),
           ('previous_absence_penalty',PREVIOUS/'models/fine_final_absence_penalty',PREVIOUS/'models/fine_final_references.npz'),
           (selected,out/'models'/f'fine_final_{selected}',out/'models/fine_final_references.npz')]
    # The old model directory name is pinned by its original saved receipt.
    if not specs[0][1].exists():raise ValueError('Original final model location differs')
    for method,folder,stats_file in specs:
        stats=load_npz(stats_file);stats['classes']=stats['classes'].tolist()
        if stats['classes']!=original['classes'].tolist():raise ValueError('Taxonomy changed')
        if not set(stats['ix']).issubset(index):raise ValueError('New markers lack matched donor observations')
        columns=[index[int(k)] for k in stats['ix']];d={k:v.copy() for k,v in data.items()}
        for k in ['x','n']:d[k]=d[k][:,columns]
        receipt=json.loads((folder/'training.json').read_text());verify(receipt['weights'])
        model=API.build_model('neural_weighting',stats,args.device)
        model.load_state_dict(torch.load(folder/'weights.pt',map_location=args.device,weights_only=True))
        pred,res=API.raw_predict(model,d,stats,args);err,valid,reasons=API.total_errors(pred,d,stats,res)
        for j in range(len(err)):
            r=dict(method=method,donor=str(d['donor'][j]),kind=str(d['kind'][j]),reference_sample=str(d['reference_sample'][j]),
                coverage_sample=str(d['sample'][j]),replicate=int(d['replicate'][j]),total_variation=float(err[j]),
                evaluable=bool(valid[j]),reason=str(reasons[j]),observed_regions=int((d['n'][j]>0).sum()),observed_CpGs=int(d['n'][j].sum()))
            for k,label in enumerate(stats['classes']):r['true_'+label]=float(d['y'][j,k]);r['predicted_'+label]=float(pred[j,k])
            rows.append(r)
        for kind in ['mixture','pure']:
            ii=d['kind']==kind;negative=ii[:,None]&valid[:,None]&(d['y']==0);positive=ii[:,None]&valid[:,None]&(d['y']>=.10)
            summaries.append(dict(method=method,kind=kind,attempts=int(ii.sum()),evaluable=int(valid[ii].sum()),donors=len(set(d['donor'][ii])),
                median_TV_pp=float(np.median(err[ii])*100),mean_TV_pp=float(np.mean(err[ii])*100),
                absent_state_false_positive_rate=float((pred[negative]>.05).mean()),
                conditional_sensitivity_true_ge_10pct=float((pred[positive]>.05).mean()),
                pure_dominant_agreement=float(((pred.argmax(1)==d['y'].argmax(1))&valid)[ii].mean()) if kind=='pure' else np.nan,
                independent_validation_study=False,native_ONT_truth=False))
        del model;gc.collect();torch.cuda.empty_cache()
    frame=pd.DataFrame(rows);summary=pd.DataFrame(summaries)
    frame.to_csv(out/'source_data/unseen_donor_predictions.csv',index=False);summary.to_csv(out/'source_data/unseen_donor_comparison.csv',index=False)
    keys=['donor','kind','reference_sample','coverage_sample','replicate']
    base=frame[frame.method=='neural_weighting_NNLS'];changes=[]
    for method,g in frame.groupby('method'):
        pair=g.merge(base,on=keys,validate='one_to_one',suffixes=('_new','_old'))
        if len(pair)!=len(base) or len(pair)!=len(g):raise ValueError('New-donor denominator differs')
        for label in original['classes']:
            if not np.array_equal(pair['true_'+label+'_new'],pair['true_'+label+'_old']):raise ValueError('New-donor truth changed')
        for (donor,kind),h in pair.groupby(['donor','kind']):
            changes.append(dict(method=method,donor=donor,kind=kind,attempts=len(h),mean_error_reduction_pp=float((h.total_variation_old-h.total_variation_new).mean()*100)))
    pd.DataFrame(changes).to_csv(out/'source_data/unseen_donor_paired_changes.csv',index=False)
    return frame,summary

def donor_level_inference(out,donors,selected):
    from scipy.stats import binomtest
    # One unit per biological donor; include every attempted mixture and do not
    # count 1,152 repeated simulations as independent biological observations.
    means=donors[donors.kind=='mixture'].groupby(['donor','method']).total_variation.mean().unstack()*100
    if len(means)!=6 or means[['neural_weighting_NNLS',selected]].isna().any().any():
        raise ValueError('Incomplete six-donor paired comparison')
    delta=means['neural_weighting_NNLS']-means[selected]
    positive=int((delta>0).sum());negative=int((delta<0).sum());nonzero=positive+negative
    result=dict(comparator='neural_weighting_NNLS',selected=selected,donors=len(means),positive_changes=positive,
        negative_changes=negative,ties=int((delta==0).sum()),mean_error_reduction_pp=float(delta.mean()),
        median_error_reduction_pp=float(delta.median()),
        test='Two-sided exact paired sign test of donor-level mean mixture-error reductions',
        p_value=float(binomtest(positive,nonzero,.5,alternative='two-sided').pvalue) if nonzero else 1.,
        exploratory=True,independent_biological_units='Six donors from one shared study',
        simulations_are_not_independent_donors=True,native_ONT_validation=False,used_for_selection=False)
    means.assign(error_reduction_pp=delta).to_csv(out/'source_data/unseen_donor_mean_errors.csv')
    write_json(out/'source_data/unseen_donor_inference.json',result)
    return means,result


def coverage_diagnostics(out,cell):
    with np.load(out/'inputs/references.npz',allow_pickle=False) as z:
        metadata=pd.DataFrame({k:z[k] for k in ['id','fine','role','group','study']})
    fitting=metadata[metadata.role.isin(['train','auxiliary_fine_reference'])&(metadata.fine!='')]
    counts=fitting.groupby('fine').agg(profiles=('id','size'),study_count=('study','nunique'),
        groups=('group','nunique'),studies=('study',lambda x:','.join(sorted(set(x)))))
    counts.to_csv(out/'source_data/fitting_reference_class_counts.csv')
    rows=[]
    for (method,sample,label),g in cell.groupby(['method','coverage_sample','cell_type']):
        pos=g[g.evaluable&(g.true_fraction>0)];neg=g[g.evaluable&(g.true_fraction==0)];high=g[g.true_fraction>=.10]
        rows.append(dict(method=method,coverage_sample=sample,cell_type=label,attempts=len(g),
            positive_attempts_all=len(high),positive_unassessable=int((~high.evaluable).sum()),
            positive_MAE=float((pos.predicted_fraction-pos.true_fraction).abs().mean()) if len(pos) else np.nan,
            false_positive_rate=float((neg.predicted_fraction>.05).mean()) if len(neg) else np.nan,
            detection_rate_all_positive_attempts=float((high.evaluable&(high.predicted_fraction>.05)).mean()) if len(high) else np.nan,
            positive_folds=pos.fold.nunique(),assessable_negative_attempts=len(neg)))
    pd.DataFrame(rows).to_csv(out/'source_data/class_detection_by_coverage.csv',index=False)
    stats=load_npz(out/'models/fine_final_references.npz');patient=load_npz(RUN.SOURCE/'inputs/patients.npz')
    names=stats['classes'].tolist();n=patient['sites'][:,stats['ix']];contrasts=[]
    for i,left in enumerate(names):
        for j,right in enumerate(names[i+1:],i+1):
            if FINE_PARENT[left]!=FINE_PARENT[right]:continue
            good=np.isfinite(stats['A'][:,i])&np.isfinite(stats['A'][:,j])
            informative=good&(np.abs(stats['A'][:,i]-stats['A'][:,j])>=.15)
            replicated=informative&(stats['studies_per_marker'][:,i]>=2)&(stats['studies_per_marker'][:,j]>=2)
            for k,sample in enumerate(patient['samples']):
                contrasts.append(dict(sample=str(sample),lineage=FINE_PARENT[left],left_cell=left,right_cell=right,
                    contrasting_regions=int(informative.sum()),measured_contrasting_regions=int(((n[k]>0)&informative).sum()),
                    measured_CpGs_in_contrasting_regions=int(n[k,informative].sum()),
                    replicated_contrasting_regions=int(replicated.sum()),measured_replicated_regions=int(((n[k]>0)&replicated).sum()),
                    measured_CpGs_in_replicated_regions=int(n[k,replicated].sum()),
                    interpretation='Coverage diagnostic; regional reference contrasts are not a calibrated detection limit'))
    contrast=pd.DataFrame(contrasts);contrast.to_csv(out/'source_data/within_lineage_marker_coverage.csv',index=False)
    return contrast


def render(out,summary,cell,epochs,donors,donor_summary,selected,contrasts,false_positives,donor_means,inference):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.colors import LinearSegmentedColormap
    evidence_blue=LinearSegmentedColormap.from_list('evidence_blue',['#f5f5f5','#acd0e5','#4d9bc6'])
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'pdf.fonttype':42,'axes.titleweight':'bold','text.color':'black'})
    confusion=[]
    with PdfPages(out/'figures/Fine_cell_reference_comparison.pdf') as pdf:
        fig,axs=plt.subplots(1,2,figsize=(14,5.3),layout='constrained')
        for ax,metric,title in zip(axs,['median_TV_pp','mean_TV_pp'],['Median mixture error','Mean mixture error']):
            g=summary.sort_values(metric)
            ax.barh(np.arange(len(g)),g[metric],color=[COLORS[m] for m in g.method])
            for i,value in enumerate(g[metric]):ax.text(value+1,i,f'{value:.1f}',va='center',weight='bold')
            ax.set_yticks(np.arange(len(g)),[NAMES[m] for m in g.method],fontsize=10);ax.invert_yaxis();ax.set_xlim(0,100)
            ax.set_xlabel('Percentage points; all 1,728 attempted mixtures');ax.set_title(title,fontsize=17);ax.spines[['top','right']].set_visible(False)
        fig.savefig(out/'figures/Fine_cell_reference_comparison.png',dpi=170);pdf.savefig(fig);plt.close(fig)
        fig,axs=plt.subplots(1,2,figsize=(13,5.2),layout='constrained')
        for ax,recipe in zip(axs,RUN.RECIPES):
            for name,g in epochs[(epochs.recipe==recipe)&epochs.model.str.endswith('_inner')].groupby('model'):
                fold=int(name.split('_fold')[1].split('_')[0]);ax.plot(g.epoch,100*g.validation_mean_TV,lw=2.2,label=f'Fold {fold+1}',color=['#2876A8','#DE683F','#28937F'][fold])
            ax.set_title(NAMES[recipe],fontsize=16);ax.set_xlabel('Epoch');ax.set_ylabel('Inner-validation mean error (pp)');ax.legend();ax.spines[['top','right']].set_visible(False)
        pdf.savefig(fig);plt.close(fig)
        for method in ['neural_weighting_NNLS',selected]:
            classes=sorted(cell.cell_type.unique());matrix=np.zeros((len(classes),len(classes)+1),int)
            for _,g in cell[cell.method==method].groupby(KEY):
                g=g.set_index('cell_type').reindex(classes)
                if g.true_fraction.max()<.99999:continue
                truth=int(g.true_fraction.to_numpy().argmax());j=len(classes) if not g.evaluable.all() else int(g.predicted_fraction.to_numpy().argmax())
                matrix[truth,j]+=1
            den=matrix.sum(1);percent=np.divide(matrix*100,den[:,None],out=np.full(matrix.shape,np.nan),where=den[:,None]>0)
            for i,label in enumerate(classes):
                for j,predicted in enumerate(classes+['Unassessed']):confusion.append(dict(method=method,true_label=label,predicted_label=predicted,count=int(matrix[i,j]),row_attempts=int(den[i]),row_percent=float(percent[i,j])))
            fig,ax=plt.subplots(figsize=(13,10),layout='constrained');im=ax.imshow(np.ma.masked_invalid(percent),vmin=0,vmax=100,cmap=evidence_blue,aspect='auto')
            ax.set_xticks(range(len(classes)+1),classes+['Unassessed'],rotation=65,ha='right',fontsize=10)
            ax.set_yticks(range(len(classes)),[f'{c} (n={den[i]})' for i,c in enumerate(classes)],fontsize=10)
            for i in range(len(classes)):
                for j in range(len(classes)+1):
                    if matrix[i,j]:ax.text(j,i,f'{percent[i,j]:.0f}',ha='center',va='center',weight='bold',fontsize=8,color='black')
            ax.set_title(NAMES[method]+' — pure-state test attempts',fontsize=17);ax.set_xlabel('Predicted dominant state');ax.set_ylabel('True state; failed attempts retained')
            fig.colorbar(im,ax=ax,shrink=.6,label='Row percentage');pdf.savefig(fig);plt.close(fig)
        fig,axs=plt.subplots(1,3,figsize=(19,5.7),layout='constrained')
        for ax,kind in zip(axs,['mixture','pure']):
            g=donor_summary[donor_summary.kind==kind]
            ax.bar(np.arange(len(g)),g.median_TV_pp,color=[COLORS[m] for m in g.method])
            for i,r in enumerate(g.itertuples()):ax.text(i,r.median_TV_pp+1,f'{r.median_TV_pp:.1f}',ha='center',weight='bold')
            ax.set_xticks(range(len(g)),[NAMES[m].replace(' + ',' +\n') for m in g.method],rotation=20,ha='right',fontsize=10)
            ax.set_ylim(0,25);ax.set_ylabel('Median error (percentage points)');ax.set_title('Six unseen donors: '+kind,fontsize=16);ax.spines[['top','right']].set_visible(False)
        ax=axs[2]
        for jitter,(_,row) in zip(np.linspace(-.05,.05,len(donor_means)),donor_means.iterrows()):
            x=np.array([0.,1.])+jitter;y=np.array([row['neural_weighting_NNLS'],row[selected]])
            ax.plot(x,y,color='#aeb4bb',lw=1.6,zorder=1)
            ax.scatter(x,y,s=100,c=[COLORS['neural_weighting_NNLS'],COLORS[selected]],edgecolors='black',linewidths=.8,zorder=2)
        ax.set_xticks([0,1],['Previous neural NNLS',NAMES[selected].replace(' + ', '\n+ ')],fontsize=10)
        ax.set_xlim(-.35,1.35);ax.set_ylim(0,float(donor_means[['neural_weighting_NNLS',selected]].max().max())*1.3)
        ax.set_ylabel('Mean mixture error per donor (pp)');ax.set_title('Paired donor comparison',fontsize=16)
        ax.text(.98,.97,f"Six biological donors\nExploratory p = {inference['p_value']:.4f}",transform=ax.transAxes,
            ha='right',va='top',fontsize=11,weight='bold')
        ax.spines[['top','right']].set_visible(False)
        pdf.savefig(fig);plt.close(fig)
        # These donors were not used for fitting or model selection. Keep all
        # failed coverage attempts in the confusion matrix as Unassessed.
        donor_confusion=[]
        classes=sorted(cell.cell_type.unique())
        pure=donors[donors.kind=='pure']
        truth_classes=[c for c in classes if (pure['true_'+c]>.99999).any()]
        fig,axs=plt.subplots(2,1,figsize=(14,9),layout='constrained',sharex=True)
        for ax,method in zip(axs,['neural_weighting_NNLS',selected]):
            g=pure[pure.method==method]
            matrix=np.zeros((len(truth_classes),len(classes)+1),int)
            for _,r in g.iterrows():
                actual=max(truth_classes,key=lambda c:r['true_'+c])
                predicted=max(classes,key=lambda c:r['predicted_'+c]) if r.evaluable else 'Unassessed'
                matrix[truth_classes.index(actual),(classes+['Unassessed']).index(predicted)]+=1
            den=matrix.sum(1)
            percent=np.divide(matrix*100,den[:,None],out=np.full(matrix.shape,np.nan),where=den[:,None]>0)
            for i,label in enumerate(truth_classes):
                for j,predicted in enumerate(classes+['Unassessed']):
                    donor_confusion.append(dict(method=method,true_label=label,predicted_label=predicted,
                        count=int(matrix[i,j]),row_attempts=int(den[i]),row_percent=float(percent[i,j]),
                        independent_validation_study=False,native_ONT_truth=False))
            im=ax.imshow(np.ma.masked_invalid(percent),vmin=0,vmax=100,cmap=evidence_blue,aspect='auto')
            ax.set_yticks(range(len(truth_classes)),[f'{c} (n={den[i]})' for i,c in enumerate(truth_classes)],fontsize=11)
            ax.set_xticks(range(len(classes)+1),classes+['Unassessed'],rotation=65,ha='right',fontsize=10)
            for i in range(len(truth_classes)):
                for j in range(len(classes)+1):
                    if matrix[i,j]:ax.text(j,i,f'{percent[i,j]:.0f}',ha='center',va='center',weight='bold',fontsize=10,
                        color='black')
            ax.set_title(NAMES[method],fontsize=16)
        axs[-1].set_xlabel('Predicted dominant state; repeated coverage masks are not independent donors')
        fig.suptitle('Six unseen donors — within-study pure-reference check',fontsize=18,weight='bold')
        fig.colorbar(im,ax=axs,shrink=.7,label='Row percentage')
        pdf.savefig(fig);plt.close(fig)
        pd.DataFrame(donor_confusion).to_csv(out/'source_data/unseen_donor_confusion_matrices.csv',index=False)
        contrast=contrasts.copy();contrast['pair']=contrast.left_cell+' / '+contrast.right_cell
        matrix=contrast.pivot(index='pair',columns='sample',values='measured_CpGs_in_replicated_regions')
        with np.load(RUN.SOURCE/'inputs/patients.npz',allow_pickle=False) as z:matrix=matrix.reindex(columns=z['samples'].tolist())
        fig,ax=plt.subplots(figsize=(13,7.5),layout='constrained')
        from matplotlib.colors import LinearSegmentedColormap
        cmap=LinearSegmentedColormap.from_list('readable_blue',['#f5f5f5','#acd0e5','#4d9bc6'])
        im=ax.imshow(np.log10(matrix.to_numpy()+1),cmap=cmap,aspect='auto')
        ax.set_yticks(range(len(matrix)),matrix.index,fontsize=10);ax.set_xticks(range(len(matrix.columns)),matrix.columns,rotation=55,ha='right')
        for i in range(len(matrix)):
            for j in range(len(matrix.columns)):ax.text(j,i,f'{matrix.iloc[i,j]:,}',ha='center',va='center',fontsize=9,weight='bold',color='black')
        ax.set_title('Measured CpGs in replicated within-lineage contrast regions',fontsize=17)
        ax.set_xlabel('Contrasts require at least two reference studies per subtype; zero can indicate a reference gap\nMeasured CpGs within contrast regions; not a calibrated detection limit')
        fig.colorbar(im,ax=ax,shrink=.7,label='log10(measured CpGs + 1)');pdf.savefig(fig);plt.close(fig)
        stress=false_positives[false_positives.scope=='mixture_contains_unrepresented_subtype']
        matrix=stress.pivot(index='cell_type',columns='method',values='false_positive_rate')*100
        numbers=stress.pivot(index='cell_type',columns='method',values='tested_negative_attempts').reindex(index=matrix.index,columns=matrix.columns)
        fig,ax=plt.subplots(figsize=(12,9),layout='constrained')
        cmap=LinearSegmentedColormap.from_list('evidence_orange',['#fbf6f1','#efb16e']);cmap.set_bad('#d4d7db')
        im=ax.imshow(np.ma.masked_invalid(matrix),cmap=cmap,vmin=0,vmax=100,aspect='auto')
        ax.set_yticks(range(len(matrix)),matrix.index,fontsize=11)
        ax.set_xticks(range(len(matrix.columns)),[NAMES[m].replace(', ', ',\n').replace(' + ', ' +\n') for m in matrix.columns],rotation=25,ha='right',fontsize=10)
        for i in range(len(matrix)):
            for j in range(len(matrix.columns)):
                value=matrix.iloc[i,j]
                label='Unassessed' if not np.isfinite(value) else f'{value:.1f}% (n={numbers.iloc[i,j]:.0f})'
                ax.text(j,i,label,ha='center',va='center',weight='bold',fontsize=8,color='black')
        ax.set_title('False subtype calls when another subtype lacks a reference',fontsize=17,weight='bold')
        ax.set_xlabel('Prediction >5% for a truly absent, reference-supported subtype; diagnostic only\nCounts vary with each model’s reference availability; this panel is not a paired comparison')
        fig.colorbar(im,ax=ax,shrink=.65,label='False-positive rate (%)')
        pdf.savefig(fig);plt.close(fig)
    pd.DataFrame(confusion).to_csv(out/'source_data/confusion_matrices.csv',index=False)

def render_saved(out):
    """Refresh plots on CPU while checking that saved scientific tables match."""
    path=out/'provenance/assessment_receipt.json';receipt=json.loads(path.read_text())
    for item in receipt['outputs']:verify(item)
    for item in json.loads((out/'provenance/policy_fine.json').read_text())['preserved_figure']:verify(item)
    _,cell,summary,_,_=read_comparison(out)
    epochs=pd.read_csv(out/'source_data/training_epochs.csv')
    donors=pd.read_csv(out/'source_data/unseen_donor_predictions.csv')
    ds=pd.read_csv(out/'source_data/unseen_donor_comparison.csv')
    contrasts=pd.read_csv(out/'source_data/within_lineage_marker_coverage.csv')
    false_positives=pd.read_csv(out/'source_data/missing_reference_false_positives.csv')
    donor_means=pd.read_csv(out/'source_data/unseen_donor_mean_errors.csv',index_col='donor')
    inference=json.loads((out/'source_data/unseen_donor_inference.json').read_text())
    selected=json.loads((out/'provenance/fine_final_selection.json').read_text())['selected_recipe']
    render(out,summary,cell,epochs,donors,ds,selected,contrasts,false_positives,donor_means,inference)
    for item in receipt['outputs']:verify(item)
    receipt.setdefault('numerical_assessment_script',receipt['script'])
    receipt.update(script=stamp(__file__),report=stamp(out/'figures/Fine_cell_reference_comparison.pdf'),
        rendered_at=now(),rendered_from_verified_saved_tables=True,CUDA_initialized_during_render=torch.cuda.is_initialized())
    write_json(path,receipt)
    print('Report refreshed; numerical tables and main Figure 4 unchanged. CUDA initialized: '+str(torch.cuda.is_initialized()))


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,default=DEFAULT);ap.add_argument('--device',default='cuda:0')
    ap.add_argument('--render-only',action='store_true',help='Render the verified saved results on CPU without training or inference')
    args=ap.parse_args();out=args.output.resolve();args.batch_size=64;torch.set_num_threads(4);start=time.monotonic()
    if args.render_only:return render_saved(out)
    if not (out/'completed_fine.json').exists():raise ValueError('Training unfinished')
    policy=json.loads((out/'provenance/policy_fine.json').read_text())
    for item in policy['preserved_figure']:verify(item)
    df,cell,summary,pairs,support=read_comparison(out)
    false_positive_folds,false_positives=missing_reference_false_positives(out,df,cell)
    false_positive_folds.to_csv(out/'source_data/missing_reference_false_positives_by_fold.csv',index=False)
    false_positives.to_csv(out/'source_data/missing_reference_false_positives.csv',index=False)
    for name,data in [('all_matched_mixtures',df),('method_comparison',summary),('fold_comparison',pairs),('class_support',support)]:data.to_csv(out/'source_data'/f'{name}.csv',index=False)
    epochs=pd.concat([pd.read_csv(p,sep='\t') for p in sorted((out/'models').glob('*/epochs.tsv'))],ignore_index=True)
    epochs.to_csv(out/'source_data/training_epochs.csv',index=False)
    donors,ds=assess_new_donors(out,args)
    contrasts=coverage_diagnostics(out,cell)
    selected=json.loads((out/'provenance/fine_final_selection.json').read_text())['selected_recipe']
    donor_means,inference=donor_level_inference(out,donors,selected)
    base=summary[summary.method=='neural_weighting_NNLS'].iloc[0];new=summary[summary.method==selected].iloc[0]
    reduction=1-new.median_TV_pp/base.median_TV_pp
    accepted=bool(new.median_TV_pp<=15 and new.p90_TV_pp<=30 and reduction>=.10 and new.numerical_failures==0)
    decision=dict(completed_at=now(),selected_recipe=selected,relative_median_error_reduction=float(reduction),
        previous_missing_class_attempts=int(base.missing_reference_class),new_missing_class_attempts=int(new.missing_reference_class),
        passes_previous_global_error_gate=accepted,state_screen='Existing >=30 positive assessable attempts across >=2 folds, positive MAE <=10 percentage points and absent-state false-positive rate <=10%; not native-ONT validation',supported_states=support[(support.method==selected)&support.supported].cell_type.tolist(),
        unseen_donor_check='Six donor IDs held out within the added GESTALT study; no independent-study or native-ONT clinical truth',
        figure4_changed=False,figure4_promoted=False,patient_CpG_calls_changed=False,elapsed_seconds=time.monotonic()-start)
    render(out,summary,cell,epochs,donors,ds,selected,contrasts,false_positives,donor_means,inference);write_json(out/'assessment.json',decision)
    lines=['Fine-cell reference expansion, 25 November 2026','',summary.to_string(index=False),'',ds.to_string(index=False),'',json.dumps(inference,indent=2),'',json.dumps(decision,indent=2),'',
        'GSE184269 contains author-normalized adult sorted-cell references. Eighteen donors are available for fitting; six entire donors remain unused until model selection is frozen.',
        'Only published fine labels enter fitting. Mixed whole blood/PBMCs and broad granulocyte profiles do not become fine-subtype truth.',
        'Original inner validation selects epochs and loss recipe. Original 1,728 development attempts and measured patient coverage masks are preserved.',
        'Unassessable attempts remain in denominators with total-variation error 1. This is mixture-fraction error, not classification accuracy.',
        'The old studies have been examined previously. New unseen donors are not an independent study for the augmented model. Simulations are not independent biological samples.',
        'The extra missing-reference stress test retains usable solver outputs for truly absent, reference-supported subtypes even when another true subtype is unrepresented. It is diagnostic and does not select a model.',
        'All native patient projections remain exploratory normal-reference allocations. No malignant-cell fractions, extra measured CpGs or single-cell resolution are inferred from this benchmark.']
    (out/'assessment_summary.txt').write_text('\n'.join(lines)+'\n')
    write_json(out/'provenance/assessment_receipt.json',dict(completed_at=now(),script=stamp(__file__),policy=stamp(out/'provenance/policy_fine.json'),
        outputs=[stamp(out/'source_data'/p) for p in ['method_comparison.csv','class_support.csv','unseen_donor_comparison.csv','unseen_donor_predictions.csv','confusion_matrices.csv','unseen_donor_confusion_matrices.csv','within_lineage_marker_coverage.csv','fitting_reference_class_counts.csv','missing_reference_false_positives.csv','missing_reference_false_positives_by_fold.csv','unseen_donor_mean_errors.csv','unseen_donor_inference.json']],
        report=stamp(out/'figures/Fine_cell_reference_comparison.pdf')))
    print(summary.to_string(index=False));print(ds.to_string(index=False));print(json.dumps(decision,indent=2))

if __name__=='__main__':main()
