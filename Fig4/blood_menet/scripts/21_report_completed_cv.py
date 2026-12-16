#!/usr/bin/env python3
"""Report completed validation folds separately from unfinished patient ensembles."""
import argparse,json
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from retraining_common import *


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);a=p.parse_args()
    out=a.source.resolve();receipt=json.loads((out/'completed.json').read_text())
    if not receipt.get('fine_neural_comparison_complete'):raise ValueError('All validation folds are required')
    for item in receipt['results']:verify(item)
    r=module('18_summarize_retraining.py','completed_cv_report');r.BASE=out;r.setup()
    epoch_data=r.epochs(BASE)
    cases=pd.read_csv(out/'source_data/heldout_mixtures.tsv',sep='\t')
    cells=pd.read_csv(out/'source_data/heldout_cell_types.tsv',sep='\t')
    pure=r.pure_predictions(cells);keys=['task','method','fold','coverage_sample','replicate']
    pure=pure.merge(cases[keys+['reason','observed_regions','simulated_CpGs']],on=keys,validate='one_to_one')
    pure.to_csv(out/'source_data/pure_simulated_predictions.csv',index=False)
    confusion=pd.DataFrame(r.confusion_records(pure,'pure_simulated_reference_with_ONT_coverage'))
    confusion.to_csv(out/'source_data/confusion_matrices.csv',index=False)
    metrics=[]
    for (task,method),g in pure.groupby(['task','method']):
        recall=g.assign(correct=g.truth==g.predicted_class).groupby('truth').correct.mean()
        metrics.append(dict(task=task,method=method,pure_examples=len(g),accuracy=float((g.truth==g.predicted_class).mean()),
            balanced_accuracy=float(recall.mean()),not_assessable=int((g.predicted_class=='Not assessable').sum())))
    pd.DataFrame(metrics).to_csv(out/'source_data/classification_metrics.csv',index=False)
    policy=json.loads((BASE/'inputs/policy.json').read_text())['validation']
    table=pd.read_csv(out/'source_data/method_comparison.tsv',sep='\t').set_index(['task','method'])
    gates=[]
    for task in ['broad','fine']:
        for method in ['coverage_flat'] if task=='broad' else list(r.NAMES):
            result=table.loc[(task,method)];baseline=table.loc[(task,'NNLS_matched_'+method)]
            relative=float((baseline.median_TV-result.median_TV)/max(1e-12,baseline.median_TV))
            gates.append(dict(task=task,method=method,relative_improvement=relative,
                passes=bool(result.median_TV<=policy['median_TV_target'] and result.p90_TV<=policy['p90_TV_target'] and relative>=policy['relative_improvement_over_matched_NNLS'])))
    pd.DataFrame(gates).to_csv(out/'source_data/reference_performance_gates.csv',index=False)
    report=out/'figures/Completed_cross_validation_report.pdf'
    with PdfPages(report) as pdf:
        fig=r.learning_plot(epoch_data);pdf.savefig(fig);plt.close(fig)
        fig=r.fraction_plot(cases);pdf.savefig(fig);fig.savefig(out/'figures/Completed_cross_validation_errors.png',dpi=170);plt.close(fig)
        for task in ['broad','fine']:
            for method in ['coverage_flat'] if task=='broad' else list(r.NAMES):
                fig,axes=plt.subplots(1,2,figsize=(26,12),layout='constrained')
                for ax,name,title in zip(axes,[method,'NNLS_matched_'+method],['A  '+r.NAMES[method],'B  Matched NNLS']):
                    r.draw_matrix(ax,confusion[(confusion.task==task)&(confusion.method==name)],title)
                fig.suptitle(('Broad lineages' if task=='broad' else 'Fine cell types')+' — pure held-out simulations',fontsize=20,fontweight='bold')
                pdf.savefig(fig);plt.close(fig)
    support=pd.read_csv(out/'source_data/class_support.tsv',sep='\t')
    count=int(((support.task=='fine') & support.supported).sum())
    text='''Completed cross-validation assessment; final patient ensembles are still training.

Three study/donor-blocked folds, 12 observed clinical coverage masks and 48 mixtures per mask/fold give 1,728 attempts per task. New and frozen models and NNLS use the same held-out profiles, mixture weights and simulated measurements. This is reference-level simulation evidence, not measured clinical cell-fraction accuracy.

Mixture error is total variation (half the sum of absolute fraction errors). Missing training classes and inadequate coverage receive an error of 1. Counts of assessable cases and reasons for failures are in the source tables. There are 285 broad and 548 fine attempts with a true class absent from the corresponding fitting references. 'Not assessable' in a confusion matrix denotes benchmark eligibility, not a calibrated classifier abstention.

Learning curves show group-separated inner validation. One epoch is 250 generated minibatches of 128 candidate synthetic mixtures; accepted mixtures are recorded in the CSV. Light curves show individual folds; bold curves show available-fold means. Dashed loss curves show training and solid curves show validation. The remaining final-model seeds do not alter these completed validation folds.

Mixture-error points show medians and bars show interquartile ranges. Confusion matrices use only pure reference simulations; numbers are counts and colours are within-true-class percentages. Synthetic repetitions are not independent biological replicates. Matching NNLS uses the network's fitting references and selected markers. The additional NNLS reference-set comparisons use all fitting groups in the outer training partition and are labelled separately.

No model is promoted from this report; current Figure 4 is unchanged. Normal-reference allocations in AML do not establish blast fractions.
'''
    text+='\nFine class/method combinations passing the prespecified support criteria: '+str(count)+'\n'
    text+='\nREFERENCE-PERFORMANCE GATES\n'+pd.DataFrame(gates).to_string(index=False)+'\n'
    (out/'figures/Completed_cross_validation_report_legend.txt').write_text(text)
    write_json(out/'provenance/report.json',dict(completed_at=now(),script=stamp(__file__),report=stamp(report),
        source_evaluation=stamp(out/'completed.json'),fine_supported_combinations=count,reference_performance_gates=gates,
        source_tables=[stamp(out/'source_data'/f) for f in ['classification_metrics.csv','confusion_matrices.csv','reference_performance_gates.csv']],figure4_changed=False))
    print(pd.DataFrame(metrics).to_string(index=False),flush=True)
    print('Fine supported class/method combinations:',count,flush=True)

if __name__=='__main__':main()
