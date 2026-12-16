#!/usr/bin/env python3
"""Validate matched comparisons, report training curves and confusion matrices."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from retraining_common import ROOT, stamp, verify, write_json, write_tsv, now
DEFAULT=ROOT/'blood_menet/retrained_20261125'
OLD=ROOT/'blood_menet/hybrid_20261124'
KEY=['task','fold','coverage_sample','replicate']
NAMES={'neural_weighting_NNLS':'Previous best: neural weights + NNLS','tuned_NNLS':'Previous tuned NNLS',
    'added_reference':'Added adult erythroid reference','absence_penalty':'Penalty for absent cell types',
    'parent_penalty':'Lineage-aware loss + absence penalty','updated_static_QP':'Updated reference, static weights'}
SHORT_NAMES={'neural_weighting_NNLS':'Previous neural\nweights + NNLS','tuned_NNLS':'Previous tuned\nNNLS',
    'added_reference':'Added erythroid\nreference','absence_penalty':'Absent-cell\npenalty',
    'parent_penalty':'Lineage-aware +\nabsent-cell penalty','updated_static_QP':'Updated reference,\nstatic weights'}
COLORS={'neural_weighting_NNLS':'#2876A8','tuned_NNLS':'#808080','added_reference':'#DE683F',
    'absence_penalty':'#28937F','parent_penalty':'#8C65AB','updated_static_QP':'#D7AC3A'}

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,default=DEFAULT)
    args=ap.parse_args();out=args.output.resolve()
    for task in ['broad','fine']:
        if not (out/f'completed_{task}.json').exists():raise ValueError('Training incomplete: '+task)
        policy=json.loads((out/'provenance'/f'policy_{task}.json').read_text())
        for item in policy['preserved_figure']:verify(item)
    previous=pd.read_csv(OLD/'source_data/heldout_mixtures.tsv',sep='\t')
    previous=previous[previous.method.isin(['neural_weighting_NNLS','tuned_NNLS'])]
    oldcells=pd.read_csv(OLD/'source_data/heldout_cell_types.tsv',sep='\t')
    oldcells=oldcells[oldcells.method.isin(['neural_weighting_NNLS','tuned_NNLS'])]
    new=pd.concat([pd.read_csv(out/'source_data'/f'{t}_heldout_mixtures.tsv',sep='\t') for t in ['broad','fine']],ignore_index=True)
    cells=pd.concat([oldcells,*[pd.read_csv(out/'source_data'/f'{t}_heldout_cell_types.tsv',sep='\t') for t in ['broad','fine']]],ignore_index=True)
    df=pd.concat([previous,new],ignore_index=True)
    if df.duplicated(KEY+['method']).any() or cells.duplicated(KEY+['method','cell_type']).any():raise ValueError('Duplicate evaluations')
    if not df.total_variation.between(0,1.000001).all():raise ValueError('Invalid mixture errors')
    # Exact keys and truths are mandatory; no resampled or favorable denominator.
    oldtruth=oldcells[oldcells.method=='neural_weighting_NNLS'][KEY+['cell_type','true_fraction']]
    summary=[];pairs=[];folds=[];support=[];ery=[];decisions=[]
    for (task,method),g in df.groupby(['task','method']):
        base=previous[(previous.task==task)&(previous.method=='neural_weighting_NNLS')]
        pair=g.merge(base,on=KEY,validate='one_to_one',suffixes=('_new','_old'))
        if len(pair)!=len(base) or len(pair)!=len(g):raise ValueError('Unmatched denominator')
        cg=cells[(cells.task==task)&(cells.method==method)]
        truth=cg.merge(oldtruth[oldtruth.task==task],on=KEY+['cell_type'],validate='one_to_one',suffixes=('_new','_old'))
        if len(truth)!=len(cg) or not np.allclose(truth.true_fraction_new,truth.true_fraction_old,atol=0,rtol=0):raise ValueError('Truth changed')
        evaluable=cg[cg.evaluable]
        mass=evaluable.groupby(KEY).predicted_fraction.sum()
        if len(mass) and not np.allclose(mass,1,atol=1e-5):raise ValueError('Predictions do not sum to one')
        summary.append(dict(task=task,method=method,attempts=len(g),evaluable=int(g.evaluable.sum()),
            median_TV_pp=float(100*g.total_variation.median()),mean_TV_pp=float(100*g.total_variation.mean()),
            p90_TV_pp=float(100*g.total_variation.quantile(.9)),
            missing_reference_class=int((g.reason=='heldout_class_missing_in_training').sum()),
            inadequate_evidence=int((g.reason=='insufficient_observed_evidence').sum()),numerical_failures=int((g.reason=='numerical_failure').sum())))
        both=pair.evaluable_new&pair.evaluable_old
        pairs.append(dict(task=task,method=method,attempts=len(pair),both_evaluable=int(both.sum()),
            mean_error_reduction_pp=float(100*(pair.total_variation_old-pair.total_variation_new).mean()),
            both_evaluable_mean_error_reduction_pp=float(100*(pair.loc[both,'total_variation_old']-pair.loc[both,'total_variation_new']).mean()),
            fraction_lower_error=float((pair.total_variation_new<pair.total_variation_old).mean())))
        for fold,h in pair.groupby('fold'):
            folds.append(dict(task=task,method=method,fold=int(fold),mean_error_reduction_pp=float(100*(h.total_variation_old-h.total_variation_new).mean())))
        for cell,h in cg.groupby('cell_type'):
            pos=h[h.evaluable&(h.true_fraction>0)];neg=h[h.evaluable&(h.true_fraction==0)]
            mae=float((pos.predicted_fraction-pos.true_fraction).abs().mean()) if len(pos) else np.nan
            fpr=float((neg.predicted_fraction>.05).mean()) if len(neg) else np.nan
            high=h[h.evaluable&(h.true_fraction>=.10)]
            sensitivity=float((high.predicted_fraction>.05).mean()) if len(high) else np.nan
            all_high=h[h.true_fraction>=.10]
            detection_all=float((all_high.evaluable&(all_high.predicted_fraction>.05)).mean()) if len(all_high) else np.nan
            supported=bool(len(pos)>=30 and pos.fold.nunique()>=2 and mae<=.10 and fpr<=.10)
            r=dict(task=task,method=method,cell_type=cell,positive_MAE=mae,false_positive_rate=fpr,
                sensitivity_at_true_fraction_10pct=sensitivity,positive_attempts=len(pos),negative_attempts=len(neg),
                sensitivity_attempts=len(high),true_ge_10pct_attempts_all=len(all_high),
                true_ge_10pct_unassessable=int((~all_high.evaluable).sum()),
                detection_rate_all_true_ge_10pct_attempts=detection_all,
                positive_folds=int(pos.fold.nunique()),supported=supported)
            support.append(r)
            if cell=='Erythroid progenitor':ery.append(r)
    sm=pd.DataFrame(summary);sp=pd.DataFrame(support);er=pd.DataFrame(ery)
    for task in ['broad','fine']:
        selected=json.loads((out/'provenance'/f'{task}_final_selection.json').read_text())['selected_recipe']
        b=sm[(sm.task==task)&(sm.method=='neural_weighting_NNLS')].iloc[0]
        n=sm[(sm.task==task)&(sm.method==selected)].iloc[0]
        eb=er[(er.task==task)&(er.method=='neural_weighting_NNLS')].iloc[0]
        en=er[(er.task==task)&(er.method==selected)].iloc[0]
        relative=1-n.median_TV_pp/b.median_TV_pp
        accuracy=bool(n.median_TV_pp<=15 and n.p90_TV_pp<=30 and relative>=.1 and n.numerical_failures==0)
        erythroid=bool(en.false_positive_rate<=eb.false_positive_rate and en.sensitivity_at_true_fraction_10pct>=eb.sensitivity_at_true_fraction_10pct-.02)
        decisions.append(dict(task=task,selected_method=selected,relative_median_error_reduction=float(relative),
            lower_development_mean_error=bool(n.mean_TV_pp<b.mean_TV_pp),passes_previous_error_gate=accuracy,
            erythroid_false_positive_and_sensitivity_gate=erythroid,
            erythroid_sensitivity_comparison_assessable=bool(pd.notna(en.sensitivity_at_true_fraction_10pct) and pd.notna(eb.sensitivity_at_true_fraction_10pct)),
            previous_erythroid_positive_attempts=int(eb.true_ge_10pct_attempts_all),
            previous_erythroid_assessable_positive_attempts=int(eb.sensitivity_attempts),
            supported_states=sp[(sp.task==task)&(sp.method==selected)&sp.supported].cell_type.tolist(),
            independent_clinical_validation=False,figure4_promoted=False))
    for name,data in [('method_comparison',summary),('paired_comparison',pairs),('fold_comparison',folds),('class_support',support),('erythroid_tradeoff',ery)]:
        pd.DataFrame(data).to_csv(out/'source_data'/f'{name}.csv',index=False)
    marker_rows=[]
    for p in sorted((out/'provenance').glob('*_fold[012].json')):
        r=json.loads(p.read_text());task,fold=p.stem.split('_fold')
        marker_rows.append(dict(task=task,fold=int(fold),original_features=r['original_features'],retained_features=r['retained_features']))
    marker_table=pd.DataFrame(marker_rows)
    marker_table.to_csv(out/'source_data/marker_coverage_changes.csv',index=False)
    df.groupby(['task','method','fold','coverage_sample'],as_index=False)[['observed_regions','observed_CpGs']].median().to_csv(out/'source_data/observed_evidence_by_sample.csv',index=False)
    epochs=pd.concat([pd.read_csv(p,sep='\t') for p in sorted((out/'models').glob('*/epochs.tsv'))],ignore_index=True)
    epochs.to_csv(out/'source_data/training_epochs.csv',index=False)
    df.to_csv(out/'source_data/all_matched_mixtures.csv',index=False)
    # A single native projection table, still explicitly exploratory.
    pd.concat([pd.read_csv(out/'source_data'/f'{t}_patient_projections.tsv',sep='\t') for t in ['broad','fine']],ignore_index=True).to_csv(out/'source_data/patient_projections.csv',index=False)
    render(out,sm,epochs,cells,er)
    write_json(out/'acceptance_decision.json',dict(completed_at=now(),report_script=stamp(__file__),decisions=decisions,
        caveats=['Previously inspected development folds; simulated mixtures are not independent biological replicates.',
                 'Added adult cultured erythroblasts support only a broad erythroid-lineage experiment, not precise stage labels.',
                 'No additional patient CpG calls, tumor-purity truth, or malignant-cell fraction truth were created.'],
        figure4_changed=False))
    lines=['Figure 4 retraining comparison','',sm.to_string(index=False),'','Selection and acceptance:',json.dumps(decisions,indent=2),'',
        'Total-variation mixture error is half the sum of absolute fraction errors. Lower is better; it is not classification accuracy.',
        'All attempted mixtures are retained. Missing-class, low-evidence and numerical failures count as error 1.',
        'Erythroid detection among all true-positive attempts counts unassessable cases as missed detections. Conditional sensitivity and its denominator are also exported.',
        'If a model has no assessable erythroid-positive cases, conditional sensitivity is undefined. The comparison is then unassessable, not evidence that the new sensitivity is worse.',
        'The added cultured study is auxiliary fitting-only and broad-only. Original study/donor tests, mixture truth and native coverage masks are retained.',
        'Nonphysical normalized reference betas were excluded, never clipped or counted as native sequencing calls.',
        'Previously inspected folds are development evidence. Shared training folds and synthetic replicates do not establish independent statistical significance.',
        'Patient projections are conditional normal-reference allocations, not validated whole-sample or blast fractions.',
        'Marker coverage is reported separately; any loss of markers is retained in the matched-comparison denominator.',marker_table.to_string(index=False),
        'Main Figure 4 remains unchanged pending validation.']
    (out/'assessment_summary.txt').write_text('\n'.join(lines)+'\n')
    print(sm.to_string(index=False));print(json.dumps(decisions,indent=2))

def render(out,summary,epochs,cells,ery):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'pdf.fonttype':42,'axes.titleweight':'bold','text.color':'black','axes.labelcolor':'black'})
    confusion=[]
    with PdfPages(out/'figures/Reference_weighting_retraining.pdf') as pdf:
        fig,axs=plt.subplots(2,2,figsize=(14,11),layout='constrained')
        for col,task in enumerate(['broad','fine']):
            ax=axs[0,col];g=summary[summary.task==task].sort_values('median_TV_pp')
            for i,r in enumerate(g.itertuples()):
                ax.barh(i,r.median_TV_pp,color=COLORS[r.method]);ax.text(r.median_TV_pp+1,i,f'{r.median_TV_pp:.1f}',va='center',fontweight='bold')
            ax.set_yticks(range(len(g)),[NAMES[x] for x in g.method],fontsize=10);ax.invert_yaxis();ax.set_xlim(0,110)
            ax.set_title('Broad lineages' if task=='broad' else 'Fine reference states',fontsize=18)
            ax.set_xlabel('Median mixture error (percentage points)');ax.spines[['top','right']].set_visible(False)
            ax=axs[1,col];g=epochs[epochs.model.str.startswith(task+'_fold')&epochs.model.str.endswith('_inner')]
            for name,h in g.groupby('model'):
                recipe=h.recipe.iloc[0];fold=int(name.split('_fold')[1].split('_')[0]);ax.plot(h.epoch,100*h.validation_mean_TV,color=COLORS[recipe],ls=['-','--',':'][fold],lw=2,label=f'{NAMES[recipe]} · fold {fold+1}')
            ax.set_xlabel('Epoch');ax.set_ylabel('Inner-validation mean mixture error (pp)');ax.set_title('Training selection',fontsize=17)
            ax.legend(fontsize=8,loc='best');ax.spines[['top','right']].set_visible(False)
        pdf.savefig(fig);fig.savefig(out/'figures/Reference_weighting_retraining.png',dpi=170);plt.close(fig)
        fig,axs=plt.subplots(1,2,figsize=(14,5),layout='constrained')
        for ax,task in zip(axs,['broad','fine']):
            g=ery[ery.task==task];positions=np.arange(len(g))
            ax.bar(positions-.18,g.false_positive_rate*100,.36,color='#D66441',label='False positive among evaluable negatives')
            ax.bar(positions+.18,g.detection_rate_all_true_ge_10pct_attempts*100,.36,color='#2C8A76',label='Detection among all ≥10% positives')
            ax.set_xticks(positions,[SHORT_NAMES[x] for x in g.method],fontsize=9);ax.set_ylim(0,105)
            ax.set_ylabel('Test mixtures in the indicated group (%)');ax.set_title(task.capitalize()+' · erythroid tradeoff',fontsize=17);ax.legend(fontsize=9);ax.spines[['top','right']].set_visible(False)
        pdf.savefig(fig);plt.close(fig)
        for task in ['broad','fine']:
            for method in ['neural_weighting_NNLS',*(['added_reference','absence_penalty'] if task=='broad' else ['absence_penalty','parent_penalty'])]:
                g=cells[(cells.task==task)&(cells.method==method)];labels=sorted(g.cell_type.unique());predlabels=labels+['Not assessable'];cm=np.zeros((len(labels),len(predlabels)),int)
                for _,case in g.groupby(KEY):
                    if case.true_fraction.max()<.99999:continue
                    truth=case.loc[case.true_fraction.idxmax(),'cell_type']
                    pred=case.loc[case.predicted_fraction.idxmax(),'cell_type'] if case.evaluable.all() else 'Not assessable'
                    cm[labels.index(truth),predlabels.index(pred)]+=1
                for i,t in enumerate(labels):
                    for j,p in enumerate(predlabels):confusion.append(dict(task=task,method=method,true_class=t,predicted_class=p,count=int(cm[i,j])))
                norm=cm/np.maximum(cm.sum(1,keepdims=True),1)
                fig,ax=plt.subplots(figsize=(12,10),layout='constrained');heat=ax.imshow(norm,vmin=0,vmax=1,cmap='Blues')
                colorbar=fig.colorbar(heat,ax=ax,shrink=.6,pad=.02);colorbar.set_label('Fraction of tests in each row')
                display=lambda names:['Erythroid lineage' if task=='broad' and name=='Erythroid progenitor' else name for name in names]
                ax.set_xticks(range(len(predlabels)),display(predlabels),rotation=55,ha='right',fontsize=10);ax.set_yticks(range(len(labels)),display(labels),fontsize=10)
                for i in range(len(labels)):
                    for j in range(len(predlabels)):
                        if cm[i,j]:ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=9,fontweight='bold',color='white' if norm[i,j]>.6 else 'black')
                ax.set_title(f'{task.capitalize()} · {NAMES[method]}',fontsize=17);ax.set_xlabel('Predicted state · pure simulated references');ax.set_ylabel('Known reference state');pdf.savefig(fig);plt.close(fig)
    pd.DataFrame(confusion).to_csv(out/'source_data/confusion_matrices.csv',index=False)

if __name__=='__main__':main()
