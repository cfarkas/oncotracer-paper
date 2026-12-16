#!/usr/bin/env python3
"""Summarize coverage strata and the repeated external check after hybrid training."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from refined_common import stamp,write_json,write_tsv,now

NAMES={'tuned_NNLS':'Tuned NNLS','static_weighted_QP':'Static weights + QP',
       'TAPE_frozen':'TAPE before adaptation','TAPE_adapted':'TAPE adapted',
       'neural_weighting_NNLS':'Neural weights + NNLS'}
COLORS=['#2876A8','#62A5B4','#E69F00','#D55E00','#8064A2']

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();out=a.output
    if not (out/'completed.json').exists():raise ValueError('Wait for the completed comparison')
    source=out/'source_data/heldout_mixtures.tsv';df=pd.read_csv(source,sep='\t')
    rows=[]
    for (task,method,sample),g in df.groupby(['task','method','coverage_sample']):
        rows.append(dict(task=task,method=method,coverage_sample=sample,attempts=len(g),
                         median_TV=float(g.total_variation.median()),mean_TV=float(g.total_variation.mean()),
                         median_observed_CpGs=float(g.observed_CpGs.median())))
    coverage=pd.DataFrame(rows);write_tsv(out/'source_data/coverage_comparison.tsv',rows)
    conditional=[]
    for (task,method),g in df.groupby(['task','method']):
        represented=g[g.reason!='heldout_class_missing_in_training']
        evaluable=g[g.evaluable]
        conditional.append(dict(task=task,method=method,all_attempts=len(g),represented_attempts=len(represented),
            represented_median_TV=float(represented.total_variation.median()) if len(represented) else None,
            evaluable_attempts=len(evaluable),evaluable_median_TV=float(evaluable.total_variation.median()) if len(evaluable) else None))
    write_tsv(out/'source_data/represented_state_comparison.tsv',conditional)
    ext_path=out/'source_data/external_sorted_simulations.tsv';external=[];ext=None
    if ext_path.exists():
        ext=pd.read_csv(ext_path,sep='\t');ext['correct']=ext.true_class==ext.predicted_class
        for (task,method),g in ext.groupby(['task','method']):
            per_profile=g.groupby('reference_index').agg(correct=('correct','mean'),error=('total_variation','mean'))
            external.append(dict(task=task,method=method,sorted_reference_profiles=len(per_profile),
                source_studies=g.study.nunique(),recorded_reference_groups=g.reference_group.nunique(),
                evaluated_labels=g.true_class.nunique(),coverage_simulations=len(g),
                mean_profile_dominant_class_agreement=float(per_profile.correct.mean()),
                mean_profile_TV=float(per_profile.error.mean()),median_case_TV=float(g.total_variation.median()),
                interpretation='Repeated external sorted-reference simulations; not measured patient fractions'))
        write_tsv(out/'source_data/external_summary.tsv',external)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'pdf.fonttype':42})
    output=out/'figures/TAPE_NNLS_coverage_and_external.pdf'
    with PdfPages(output) as pdf:
        tasks=sorted(df.task.unique())
        fig,axs=plt.subplots(1,len(tasks),figsize=(7.5*len(tasks),6),squeeze=False,layout='constrained')
        for ax,task in zip(axs[0],tasks):
            g=coverage[coverage.task==task];base=g[g.method=='tuned_NNLS'].sort_values('median_observed_CpGs');order=base.coverage_sample.tolist()
            for method,color in zip(NAMES,COLORS):
                h=g[g.method==method].set_index('coverage_sample').reindex(order)
                ax.plot(range(len(order)),h.median_TV*100,'o-',ms=6,lw=2,color=color,label=NAMES[method])
            ax.set_xticks(range(len(order)),order,rotation=55,ha='right',fontsize=10)
            ax.set_ylim(-2,102);ax.set_ylabel('Median simulated-mixture error (pp)')
            ax.set_xlabel('Coverage masks ordered by observed marker CpGs')
            ax.set_title(task.capitalize()+' · coverage sensitivity',fontweight='bold',fontsize=17)
            ax.spines[['top','right']].set_visible(False)
        axs[0,-1].legend(fontsize=10,loc='upper right')
        pdf.savefig(fig);plt.close(fig)
        if external:
            summary=pd.DataFrame(external)
            fig,axs=plt.subplots(1,len(tasks),figsize=(7.5*len(tasks),6),squeeze=False,layout='constrained')
            for ax,task in zip(axs[0],tasks):
                g=summary[summary.task==task].set_index('method')
                for i,(method,color) in enumerate(zip(NAMES,COLORS)):
                    value=100*g.loc[method,'mean_profile_dominant_class_agreement']
                    ax.barh(i,value,color=color);ax.text(value+1,i,f'{value:.1f}%',va='center',fontweight='bold',color='black')
                ax.set_yticks(range(len(NAMES)),list(NAMES.values()));ax.invert_yaxis();ax.set_xlim(0,115)
                ax.set_xlabel('Dominant-state agreement, averaged per reference (%)')
                ax.set_title(task.capitalize()+' · repeated external check',fontweight='bold',fontsize=17)
                ax.spines[['top','right']].set_visible(False)
            pdf.savefig(fig);plt.close(fig)
    note=('Coverage comparisons use synthetic mixtures at each sample\'s coverage, not known patient cell fractions.\n'
          'External agreement is calculated within each sorted reference across the 12 coverage masks, then averaged across reference profiles.\n'
          'Reference profiles and simulated masks are not counts of independent donors. GSE35069 has been examined in prior development.\n')
    (out/'figures/TAPE_NNLS_coverage_and_external_legend.txt').write_text(note)
    inputs=[stamp(source)]+([stamp(ext_path)] if ext_path.exists() else [])
    outputs=[stamp(output),stamp(out/'source_data/coverage_comparison.tsv'),stamp(out/'source_data/represented_state_comparison.tsv')]
    if external:outputs.append(stamp(out/'source_data/external_summary.tsv'))
    write_json(out/'provenance/additional_report.json',dict(created_at=now(),script=stamp(__file__),inputs=inputs,outputs=outputs))
    if external:print(pd.DataFrame(external).to_string(index=False))

if __name__=='__main__':main()
