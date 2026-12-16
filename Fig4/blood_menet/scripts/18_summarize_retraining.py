#!/usr/bin/env python3
"""Export epochs, fraction-error comparisons and correctly scoped confusion matrices."""
import argparse,re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from retraining_common import *

NAMES={'value_only':'Methylation only','coverage_flat':'Coverage aware','coverage_hierarchy':'Hierarchical',
       'coverage_single_profile':'Single-profile sampling control'}
COLORS={'value_only':'#C96732','coverage_flat':'#237AA5','coverage_hierarchy':'#78519E','coverage_single_profile':'#26816B'}

def setup():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.titleweight':'bold','axes.labelcolor':'black',
        'text.color':'black','xtick.color':'black','ytick.color':'black','pdf.fonttype':42})
    (BASE/'figures').mkdir(exist_ok=True)


def epochs(source=None):
    source=BASE if source is None else source
    frames=[]
    for p in sorted((source/'models').glob('*/learning_curve.tsv')):
        match=re.fullmatch(r'(broad|fine)_(.*)_fold(-?\d+)_seed(\d+)',p.parent.name)
        if not match:continue
        frame=pd.read_csv(p,sep='\t')
        if 'epoch' not in frame:frame['epoch']=((frame.step+249)//250).astype(int)
        frame['task']=match[1];frame['strategy']=match[2];frame['fold']=int(match[3]);frame['seed']=int(match[4]);frame['model']=p.parent.name
        frames.append(frame)
    if not frames:return pd.DataFrame()
    data=pd.concat(frames,ignore_index=True);data.to_csv(BASE/'source_data/training_epochs.csv',index=False)
    return data


def learning_plot(data):
    fig,axes=plt.subplots(2,2,figsize=(15,10),layout='constrained')
    for row,task in enumerate(['broad','fine']):
        for col,(field,label) in enumerate([('inner_cross_entropy','Cross-entropy (solid: validation; dashed: training)'),('inner_median_TV','Validation fraction error (pp)')]):
            ax=axes[row,col]
            for method,color in COLORS.items():
                group=data[(data.task==task)&(data.strategy==method)&(data.fold>=0)]
                if not len(group):continue
                for _,g in group.groupby('model'):
                    scale=100 if col else 1
                    ax.plot(g.epoch,g[field]*scale,color=color,alpha=.3,lw=1)
                means=group.groupby('epoch')[field].mean();ax.plot(means.index,means.to_numpy()*scale,color=color,lw=2.5,label=NAMES[method])
                if col==0:
                    loss=group.groupby('epoch').train_loss.mean();ax.plot(loss.index,loss.to_numpy(),color=color,lw=2,ls='--')
            ax.set_title(('Broad lineages' if task=='broad' else 'Fine cell types')+' — '+label,loc='left',fontsize=13)
            ax.set_xlabel('Epoch (250 generated minibatches)');ax.set_ylabel(label);ax.spines[['top','right']].set_visible(False)
            if col:ax.set_ylim(0,100)
    handles,labels=axes[1,0].get_legend_handles_labels()
    if handles:fig.legend(handles,labels,loc='outside lower center',ncol=2,fontsize=11,frameon=False)
    fig.suptitle('Training from scratch with study/donor-separated validation',fontsize=18,fontweight='bold')
    return fig


def pure_predictions(cells):
    keys=['task','method','fold','coverage_sample','replicate']
    groups=cells.groupby(keys,sort=False)
    pure=groups.true_fraction.agg(lambda v:int((v>1e-7).sum())==1)
    ids=pure[pure].index
    chosen=cells.set_index(keys).loc[ids].reset_index() if len(ids) else cells.iloc[:0].copy()
    records=[]
    for key,g in chosen.groupby(keys,sort=False):
        truth=g.loc[g.true_fraction.idxmax(),'cell_type'];valid=bool(g.evaluable.iloc[0])
        prediction=g.loc[g.predicted_fraction.idxmax(),'cell_type'] if valid and g.predicted_fraction.notna().any() else 'Not assessable'
        records.append(dict(zip(keys,key),truth=truth,predicted_class=prediction,evaluable=valid))
    return pd.DataFrame(records)


def confusion_records(frame,dataset):
    result=[]
    for (task,method),g in frame.groupby(['task','method']):
        labels=sorted(set(g.truth)|set(g.predicted_class)-{'Not assessable'})
        if 'Not assessable' in set(g.predicted_class):labels+=['Not assessable']
        for truth in sorted(set(g.truth)):
            subset=g[g.truth==truth];counts=subset.predicted_class.value_counts()
            for prediction in labels:
                result.append(dict(dataset=dataset,task=task,method=method,true_class=truth,predicted_class=prediction,
                    count=int(counts.get(prediction,0)),true_class_total=len(subset),row_percent=float(100*counts.get(prediction,0)/len(subset))))
    return result


def draw_matrix(ax,frame,title):
    if not len(frame):ax.text(.5,.5,'No labelled examples',ha='center',va='center');ax.axis('off');return
    counts=frame.pivot(index='true_class',columns='predicted_class',values='count').fillna(0)
    truth=list(counts.index);columns=sorted(set(counts.columns)-{'Not assessable'})
    if 'Not assessable' in counts:columns+=['Not assessable']
    counts=counts.reindex(columns=columns,fill_value=0);percent=counts.div(counts.sum(1),axis=0)*100
    from matplotlib.colors import LinearSegmentedColormap
    cmap=LinearSegmentedColormap.from_list('readable_blue',['#FFFFFF','#93BFDA'])
    im=ax.imshow(percent.to_numpy(),vmin=0,vmax=100,cmap=cmap,aspect='auto')
    ax.set_xticks(range(len(columns)),columns,rotation=65,ha='right',fontsize=9)
    ax.set_yticks(range(len(truth)),truth,fontsize=10);ax.set_ylabel('Known reference label');ax.set_xlabel('Predicted label')
    ax.set_title(title,loc='left',fontsize=15,pad=12)
    for i in range(len(truth)):
        for j in range(len(columns)):
            value=int(counts.iloc[i,j])
            if value:ax.text(j,i,str(value),ha='center',va='center',fontsize=9,fontweight='bold',color='black')
    ax.figure.colorbar(im,ax=ax,fraction=.025,pad=.02,label='Within true class (%)')


def fraction_plot(cases):
    fig,axes=plt.subplots(1,2,figsize=(16,7),layout='constrained')
    for ax,task in zip(axes,['broad','fine']):
        methods=['coverage_flat'] if task=='broad' else [m for m in NAMES if ((cases.task==task)&(cases.method==m)).any()]
        for i,method in enumerate(methods):
            for shift,name,marker,color,label in [(-.19,'previous_'+method,'^','#222222','Frozen previous model'),
                (0.,'NNLS_matched_'+method,'s','#9A9A9A','Matched NNLS'),(.19,method,'o',COLORS[method],'Current model')]:
                values=cases[(cases.task==task)&(cases.method==name)].total_variation.to_numpy()*100
                if not len(values):continue
                q=np.quantile(values,[.25,.5,.75])
                ax.errorbar(i+shift,q[1],yerr=[[q[1]-q[0]],[q[2]-q[1]]],fmt=marker,color=color,ms=8,capsize=4,lw=2,label=label if i==0 else None)
        ax.set_xticks(range(len(methods)),[NAMES[m].replace('Single-profile sampling control','Sampling control') for m in methods],rotation=20,ha='right')
        ax.set_ylim(-3,103);ax.set_ylabel('Median mixture fraction error (percentage points)')
        ax.set_title('Broad lineages' if task=='broad' else 'Fine cell types',loc='left',fontsize=16)
        ax.spines[['top','right']].set_visible(False);ax.legend(loc='lower left',fontsize=10,frameon=False)
    fig.suptitle('Held-out mixtures: medians and interquartile ranges',fontsize=19,fontweight='bold')
    return fig


def summarize(learning_only=False,baseline_only=False):
    global BASE
    source=FROZEN if baseline_only else BASE
    if baseline_only:BASE=BASE/'baseline';(BASE/'source_data').mkdir(parents=True,exist_ok=True)
    setup();data=epochs(source)
    if len(data):
        fig=learning_plot(data);fig.savefig(BASE/'figures/training_epochs.pdf');fig.savefig(BASE/'figures/training_epochs.png',dpi=160);plt.close(fig)
    if learning_only:return
    external=pd.read_csv(source/'source_data/external_sorted_test.tsv',sep='\t')
    cells=pd.read_csv(source/'source_data/heldout_cell_types.tsv',sep='\t')
    pure=pure_predictions(cells)
    attempts=pd.read_csv(source/'source_data/heldout_mixtures.tsv',sep='\t')
    keys=['task','method','fold','coverage_sample','replicate']
    pure=pure.merge(attempts[keys+['reason','observed_regions','simulated_CpGs']],on=keys,validate='one_to_one')
    pure.to_csv(BASE/'source_data/pure_simulated_predictions.csv',index=False)
    confusion=pd.DataFrame(confusion_records(external,'external_sorted_array')+confusion_records(pure,'pure_simulated_reference_with_ONT_coverage'))
    confusion.to_csv(BASE/'source_data/confusion_matrices.csv',index=False)
    metrics=[]
    for dataset,frame in [('external_sorted_array',external),('pure_simulated_reference_with_ONT_coverage',pure)]:
        for (task,method),g in frame.groupby(['task','method']):
            recalls=g.assign(correct=g.truth==g.predicted_class).groupby('truth').correct.mean()
            metrics.append(dict(dataset=dataset,task=task,method=method,examples=len(g),accuracy=float((g.truth==g.predicted_class).mean()),
                balanced_accuracy=float(recalls.mean()),unevaluable_cases=int((g.predicted_class=='Not assessable').sum()),
                missing_training_class_cases=int((g['reason']=='heldout_class_missing_in_training').sum()) if 'reason' in g else 0,
                interpretation='Sorted-array labels' if dataset=='external_sorted_array' else 'Synthetic pure references; repeated simulations are not independent donors'))
    pd.DataFrame(metrics).to_csv(BASE/'source_data/classification_metrics.csv',index=False)
    with PdfPages(BASE/'figures/training_and_confusion_matrices.pdf') as pdf:
        if len(data):fig=learning_plot(data);pdf.savefig(fig);plt.close(fig)
        fig=fraction_plot(attempts);pdf.savefig(fig);fig.savefig(BASE/'figures/mixture_fraction_errors.pdf');plt.close(fig)
        for task in ['broad','fine']:
            methods=['coverage_flat'] if task=='broad' else list(NAMES)
            for method in methods:
                if not ((confusion.task==task)&(confusion.method==method)).any():continue
                fig,axes=plt.subplots(1,2,figsize=(26,12),layout='constrained')
                for ax,dataset,title in zip(axes,['external_sorted_array','pure_simulated_reference_with_ONT_coverage'],
                    ['A  Training-excluded sorted-cell study','B  Pure simulated references with ONT coverage masks']):
                    g=confusion[(confusion.dataset==dataset)&(confusion.task==task)&(confusion.method==method)]
                    draw_matrix(ax,g,title)
                fig.suptitle(NAMES[method]+' — '+('broad lineages' if task=='broad' else 'fine cell types'),fontsize=20,fontweight='bold')
                pdf.savefig(fig);fig.savefig(BASE/'figures'/f'confusion_{task}_{method}.png',dpi=160);plt.close(fig)
    if baseline_only:
        write_json(BASE/'provenance.json',dict(created_at=now(),source=str(FROZEN),script=stamp(__file__),
            original_models_unchanged=True,epoch_definition='Reported minibatch step divided into blocks of 250; no claim of finite-data epochs',
            report=stamp(BASE/'figures/training_and_confusion_matrices.pdf')))
        return
    policy=json.loads((BASE/'inputs/policy.json').read_text());p=policy['validation']
    comparison=pd.read_csv(BASE/'source_data/method_comparison.tsv',sep='\t');decisions=[]
    for task in ['broad','fine']:
        for method in ['coverage_flat'] if task=='broad' else list(NAMES):
            row=comparison[(comparison.task==task)&(comparison.method==method)].iloc[0]
            baseline=comparison[(comparison.task==task)&(comparison.method=='NNLS_matched_'+method)].iloc[0]
            relative=(baseline.median_TV-row.median_TV)/max(1e-12,baseline.median_TV)
            decisions.append(dict(task=task,method=method,relative_median_improvement=float(relative),
                passes=bool(row.median_TV<=p['median_TV_target'] and row.p90_TV<=p['p90_TV_target'] and relative>=p['relative_improvement_over_matched_NNLS'])))
    decision=json.loads((BASE/'publication_decision.json').read_text());decision['decisions']=decisions
    write_json(BASE/'publication_decision.json',decision);pd.DataFrame(decisions).to_csv(BASE/'source_data/promotion_gates.csv',index=False)
    write_json(BASE/'provenance/diagnostics.json',dict(completed_at=now(),script=stamp(__file__),
        outputs=[stamp(BASE/'source_data'/p) for p in ['training_epochs.csv','confusion_matrices.csv','classification_metrics.csv','promotion_gates.csv']],
        figures=[stamp(BASE/'figures/training_and_confusion_matrices.pdf')],
        confusion_scope='Known sorted labels and pure simulated mixtures only; no confusion matrix claimed for unlabelled clinical bulk samples',
        epochs='250 generated minibatches per epoch, not passes over independent patient samples'))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--learning-only',action='store_true');p.add_argument('--baseline-only',action='store_true');a=p.parse_args();summarize(a.learning_only,a.baseline_only)
