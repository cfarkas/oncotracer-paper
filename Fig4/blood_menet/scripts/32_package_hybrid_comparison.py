#!/usr/bin/env python3
"""Package validated development/external comparisons and complete resource accounting."""
import argparse,json,subprocess,textwrap
from pathlib import Path
import pandas as pd
from refined_common import stamp,verify,write_json,write_tsv,now

NAMES={'tuned_NNLS':'Tuned NNLS','static_weighted_QP':'Static weights + QP',
       'TAPE_frozen':'TAPE before adaptation','TAPE_adapted':'TAPE selected adaptation',
       'neural_weighting_NNLS':'Neural weights + NNLS'}


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();out=a.output
    for name in ['validation.json','new_normal_holdout/validation.json']:
        if not json.loads((out/name).read_text())['all_passed']:raise ValueError('Validation failed: '+name)
    completion=json.loads((out/'completed.json').read_text());external=json.loads((out/'new_normal_holdout/assessment.json').read_text())
    extra=json.loads((out/'provenance/additional_report.json').read_text())
    policy=json.loads((out/'inputs/policy.json').read_text())
    model_receipts=[]
    for path in sorted((out/'models').glob('*/training.json')):
        record=json.loads(path.read_text())
        if record['identity']['run']!=completion['identity']:raise ValueError('Model belongs to another experiment: '+str(path))
        if record['identity']['reference_sha256']!=policy['inputs'][0]['sha256']:raise ValueError('Model reference identity differs: '+str(path))
        verify(record['weights']);verify(record['history']);model_receipts.append(stamp(path))
    for item in json.loads((out/'provenance/final_models.json').read_text()):verify(item['training'])
    for item in completion['output_files']+external['outputs']+extra['outputs']+policy['preserved_figure']:verify(item)
    write_json(out/'provenance/model_receipt_validation.json',dict(validated_at=now(),models_checked=len(model_receipts),
        identity=completion['identity'],model_receipts=model_receipts,all_passed=True,figure4_preserved=True))
    development=pd.read_csv(out/'source_data/method_comparison.tsv',sep='\t')
    heldout=pd.read_csv(out/'new_normal_holdout/source_data/method_comparison.tsv',sep='\t')
    conditional=pd.read_csv(out/'source_data/represented_state_comparison.tsv',sep='\t').set_index(['task','method'])
    rows=[]
    for dataset,data in [('Development folds',development),('New held-out publication family',heldout)]:
        for r in data.to_dict('records'):
            task=r.get('task',r.get('model_resolution'))
            represented=conditional.loc[(task,r['method'])] if dataset=='Development folds' else None
            rows.append(dict(dataset=dataset,model_resolution=task,evaluated_resolution=task if dataset=='Development folds' else 'broad',
                method=r['method'],attempts=r['attempts'],evaluable=r['evaluable'],median_TV_pp=100*r['median_TV'],
                mean_TV_pp=100*r['mean_TV'],p90_TV_pp=100*r['p90_TV'],
                represented_attempts=int(represented.represented_attempts) if represented is not None else r['attempts'],
                represented_median_TV_pp=100*float(represented.represented_median_TV) if represented is not None else 100*r['median_TV'],
                fine_subtype_truth_available=dataset=='Development folds' and task=='fine'))
    external_predictions=pd.read_csv(out/'new_normal_holdout/source_data/heldout_predictions.tsv',sep='\t')
    class_metrics=[]
    for (resolution,method),g in external_predictions.groupby(['model_resolution','method']):
        for column in sorted(c for c in g if c.startswith('true_')):
            label=column[5:];predicted='predicted_'+label
            positive=g[g.evaluable&(g[column]>0)];negative=g[g.evaluable&(g[column]==0)]
            class_metrics.append(dict(model_resolution=resolution,evaluated_resolution='broad',method=method,cell_type=label,
                positive_cases=len(positive),negative_cases=len(negative),
                positive_MAE=float((positive[predicted]-positive[column]).abs().mean()) if len(positive) else None,
                false_positive_rate=float((negative[predicted]>.05).mean()) if len(negative) else None,
                fine_subtype_truth_available=False))
    write_tsv(out/'source_data/new_cohort_broad_state_metrics.tsv',class_metrics)
    table=pd.DataFrame(rows);write_tsv(out/'source_data/complete_method_comparison.tsv',rows)
    table.to_csv(out/'source_data/complete_method_comparison.csv',index=False)
    patient=pd.read_csv(out/'source_data/patient_projections.tsv',sep='\t')
    patient['percentage']=100*patient['fraction']
    patient.to_csv(out/'source_data/patient_projections.csv',index=False)
    resources=[dict(process='main_training_evaluation',**{k:completion[k] for k in ['elapsed_seconds','cpu_seconds','CPU_threads','peak_RSS_GiB','peak_GPU_allocated_GiB']})]
    for path in sorted((out/'prefit').glob('*/completed.json')):
        r=json.loads(path.read_text())
        resources.append(dict(process='prefit_'+path.parent.name,**{k:r[k] for k in ['elapsed_seconds','cpu_seconds','CPU_threads','peak_RSS_GiB','peak_GPU_allocated_GiB']}))
    if 'resources' in external:
        r=external['resources'];resources.append(dict(process='new_normal_holdout_evaluation',**{k:r[k] for k in ['elapsed_seconds','cpu_seconds','CPU_threads','peak_RSS_GiB','peak_GPU_allocated_GiB']}))
    write_tsv(out/'source_data/complete_resource_use.tsv',resources)
    schedule=out/'provenance/parallel_scheduling.json'
    parallel=json.loads(schedule.read_text()) if schedule.exists() else None
    if parallel:
        for worker in parallel['workers']:
            if not (out/'prefit'/f"{worker['task']}_fold{worker['fold']}"/'completed.json').exists():raise ValueError('A parallel worker has not completed')
    max_threads=parallel['maximum_simultaneous_CPU_threads'] if parallel else completion['CPU_threads']
    broad_external=heldout[heldout.model_resolution=='broad'].set_index('method')
    aggregated_external=heldout[heldout.model_resolution=='fine'].set_index('method')
    state_metrics=pd.DataFrame(class_metrics)
    erythroid=state_metrics[(state_metrics.method=='neural_weighting_NNLS')&(state_metrics.cell_type=='Erythroid progenitor')].set_index('model_resolution')
    fine_supported=next(d['supported_states'] for d in json.loads((out/'acceptance_decision.json').read_text())['decisions'] if d['task']=='fine' and d['method']=='neural_weighting_NNLS')
    fine_note=('No fine state met the prespecified per-state development criteria.' if not fine_supported else 'Fine states meeting development criteria: '+', '.join(fine_supported)+'.')
    result_note=(f"Results: new-cohort broad-mixture median error was {100*broad_external.loc['tuned_NNLS','median_TV']:.1f} pp for tuned NNLS and "
        f"{100*broad_external.loc['neural_weighting_NNLS','median_TV']:.1f} pp for neural weighting; TAPE had {100*broad_external.loc['TAPE_adapted','median_TV']:.1f} pp error. "
        f"For fine models evaluated after aggregation to broad labels, NNLS and neural weighting had {100*aggregated_external.loc['tuned_NNLS','median_TV']:.1f} and "
        f"{100*aggregated_external.loc['neural_weighting_NNLS','median_TV']:.1f} pp error. "+fine_note+' '+
        f"Spurious lineage assignments remain: neural weighting assigned more than 5% erythroid contribution in {100*erythroid.loc['broad','false_positive_rate']:.1f}% of assessable broad-model mixtures "
        f"and {100*erythroid.loc['fine','false_positive_rate']:.1f}% of assessable fine-model mixtures after aggregation, although these mixtures contained no erythroid reference. Figure 4 is retained unchanged.")
    brief=['TAPE methylation adaptation and neural weighting + NNLS comparison',result_note,
        'Errors are total variation in percentage points: half the sum of absolute composition errors; lower is better.',
        'Primary errors retain inadequate coverage, unsupported reference classes and numerical failures with maximum error.',
        'Represented-state errors exclude only cases with true classes missing from fitting references; coverage and numerical failures remain penalized.',
        'Development folds were examined previously. The new GSE166844 publication family was held out from all fitting and model selection.',
        'External labels cover five broad populations only. Fine-model outputs are aggregated to broad parents for this test.',
        'All mixtures use reference methylation with native coverage masks; no measured patient fractions or native ONT validation truth are available.',
        'TAPE is adapted from a published RNA model; these results describe this methylation implementation and tested training budget.',
        'No Figure 4 cell fractions or clinical classifications were replaced.',
        '',table.round(3).to_string(index=False),'',
        'Per-process resource measurements (peak memory is per process, not an observed simultaneous aggregate):',
        pd.DataFrame(resources).round(3).to_string(index=False),
        f'Maximum configured concurrent CPU threads: {max_threads}; GPU: one RTX A5000.',
        f"Total measured CPU hours across these processes: {sum(r['cpu_seconds'] for r in resources)/3600:.3f}",
        'Parallel process elapsed times must not be added to infer wall-clock time. System/GPU monitoring and receipts are in provenance.',
        'Synthetic mixtures and twin-cohort individuals are not treated as independent biological replicates for p values.']
    (out/'comparison_summary.txt').write_text('\n'.join(brief)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'pdf.fonttype':42})
    fig,axs=plt.subplots(2,2,figsize=(15,10),layout='constrained')
    colors=['#2876A8','#62A5B4','#E69F00','#D55E00','#8064A2']
    titles=['Development: broad lineages','Development: fine states','New cohort: broad models','New cohort: fine models → broad labels']
    for ax,(dataset,task),title in zip(axs.flat,[('Development folds','broad'),('Development folds','fine'),('New held-out publication family','broad'),('New held-out publication family','fine')],titles):
        selected=table[(table.dataset==dataset)&(table.model_resolution==task)].set_index('method')
        for i,(method,color) in enumerate(zip(NAMES,colors)):
            value=selected.loc[method,'median_TV_pp'];ax.barh(i,value,color=color,height=.68)
            ax.text(value+1,i,f'{value:.1f}',va='center',fontweight='bold',color='black')
            if dataset=='Development folds':
                ax.plot(selected.loc[method,'represented_median_TV_pp'],i,'o',color='black',ms=6,zorder=4)
        ax.set_yticks(range(5),list(NAMES.values()),fontsize=11);ax.invert_yaxis();ax.set_xlim(0,109)
        ax.set_xlabel('Median mixture error (percentage points)');ax.set_title(title,fontweight='bold',fontsize=16)
        ax.spines[['top','right']].set_visible(False)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(facecolor='#888888',label='Bars: all attempted mixtures'),
        Line2D([0],[0],marker='o',color='black',ls='',label='Development dots: true states represented in fitting references')],
        loc='outside lower center',ncols=2,frameon=False,fontsize=11)
    cover=out/'figures/TAPE_NNLS_comparison_overview.pdf';fig.savefig(cover);fig.savefig(cover.with_suffix('.png'),dpi=180);plt.close(fig)
    legend_paragraphs=[result_note,
        'Training: 180 admitted normal profiles from seven studies for nine broad classes; 159 profiles have labels for the 17 fine states. The 12 blood/marrow samples supply observed coverage masks. The three development folds were examined in earlier work.',
        'Methods: TAPE uses the pinned published RNA autoencoder architecture, adapted here for methylation beta values, coverage, missingness and bounded signatures. It is trained on methylation references. Adaptation budgets of 0, 10 or 30 updates are selected only on inner validation; zero means no adaptation was supported. Neural weighting learns bounded regional weights around a fixed reference and estimates fractions through a differentiable nonnegative, sum-to-one quadratic program. Static weights plus the same solver isolate the effect of learning weights.',
        'Error: total variation is half the sum of absolute fraction errors. Values are expressed in percentage points; lower is better. This is a mixture-composition error, not a classification accuracy. Unsupported true classes, inadequate coverage and numerical failures remain in the primary denominator with maximum error. Black dots on the overview show development error after excluding only cases whose true classes lack fitting references; coverage/numerical failures remain included.',
        'Development: 48 attempts per each of 12 coverage masks and three folds give 1,728 attempts per resolution and method. All methods use identical observed regions and simulated measurements within a task. Epoch curves show inner-validation mean error; each simulated epoch contains 75 generated minibatches. Confusion matrices use pure simulated references, show counts, and color each row by its proportion. Not assessable includes missing reference classes, inadequate coverage and numerical failures.',
        'New external cohort: GSE166844 contains 141 retained sorted profiles from 29 individual identifiers in a monozygotic-twin cohort. GSE103541 shares 136 array identifiers and belongs to the same publication family; it is excluded. No publication/GSM/array-ID overlap was detected with fitting studies. This cohort was not used to select markers, epochs, adaptation budgets or checkpoints.',
        'External truth covers B cells, CD4 T cells, CD8 T cells, monocytes and granulocytes only. Sixteen synthetic mixtures per individual and coverage mask give 5,568 attempts per method and model resolution. Fine-model outputs are aggregated to their broad parents for evaluation; this does not validate fine subtypes. The additional GSE35069 sorted-reference check has been inspected previously and is labelled as a repeated external check.',
        'Interpretation: these are reference-derived simulations at native coverage, not native ONT mixtures with independently measured fractions. Patient outputs are conditional allocations among normal reference states, not calibrated cell counts or blast fractions. Synthetic replicates and twin individuals are not treated as independent biological replicates for significance tests. Figure 4 remains unchanged.',
        f'Resources: one NVIDIA RTX A5000, up to {max_threads} configured CPU threads across concurrent training processes. Main, prefit-worker and external-evaluation CPU time and peak memory are recorded separately in complete_resource_use.tsv. Their elapsed times overlap and must not be summed as wall-clock time.',
        'Sources: TAPE, Nature Communications 2022, doi:10.1038/s41467-022-34550-9; upstream commit 8ffb2f4600e1cbc689c6b1b1f428e1ddac773c6e. New cohort: GSE166844, PMID 33739972, doi:10.1371/journal.pgen.1009443. Full inputs, source hashes, selection records and validation checks accompany this PDF.'
    ]
    legend_text='\n\n'.join(legend_paragraphs)
    (out/'figures/TAPE_NNLS_comparison_legend.txt').write_text(legend_text+'\n')
    fig=plt.figure(figsize=(15,10));fig.text(.04,.96,'Comparison legend',fontsize=20,fontweight='bold',va='top')
    fig.text(.04,.90,'\n\n'.join(textwrap.fill(t,155) for t in legend_paragraphs),fontsize=11,va='top',linespacing=1.3)
    legend=out/'figures/TAPE_NNLS_comparison_legend.pdf';fig.savefig(legend);plt.close(fig)
    combined=out/'figures/TAPE_NNLS_complete_comparison.pdf'
    components=[cover,legend,out/'figures/TAPE_NNLS_comparison.pdf',out/'figures/TAPE_NNLS_coverage_and_external.pdf',out/'new_normal_holdout/figures/new_normal_holdout.pdf']
    subprocess.run(['pdfunite',*[str(p) for p in components],str(combined)],check=True)
    write_json(out/'provenance/complete_report.json',dict(created_at=now(),script=stamp(__file__),
        main=stamp(out/'completed.json'),new_holdout=stamp(out/'new_normal_holdout/assessment.json'),
        source_components=[stamp(p) for p in components],maximum_configured_CPU_threads=max_threads,
        total_measured_cpu_seconds=sum(r['cpu_seconds'] for r in resources),
        outputs=[stamp(p) for p in [combined,cover.with_suffix('.png'),out/'comparison_summary.txt',out/'source_data/complete_method_comparison.tsv',out/'source_data/complete_method_comparison.csv',out/'source_data/patient_projections.csv',out/'source_data/complete_resource_use.tsv',out/'source_data/new_cohort_broad_state_metrics.tsv']]))
    print(table.round(3).to_string(index=False))

if __name__=='__main__':main()
