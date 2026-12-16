#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Validate and report the reference-correction experiment without promotion."""
import argparse,json,textwrap
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from retraining_common import module,load_npz,stamp,verify,write_json,now
RUN=module('24_compare_tape_nnls.py','correction_report_api')
DEFAULT=RUN.ROOT/'blood_menet/reference_correction_20261124'
METHODS=['tuned_NNLS','neural_weighting_NNLS','selected_reference_correction']
LABELS={'tuned_NNLS':'Tuned NNLS','neural_weighting_NNLS':'Neural weighting + NNLS','selected_reference_correction':'Study-aware correction'}
COLORS={'tuned_NNLS':'#2879A3','neural_weighting_NNLS':'#D66532','selected_reference_correction':'#368167'}


def read(path):return pd.read_csv(path,sep='\t')

def save(path,table):
    table.to_csv(path.with_suffix('.tsv'),sep='\t',index=False)
    table.to_csv(path.with_suffix('.csv'),index=False)


def mean_comparison(frame,group):
    rows=[]
    for key,z in frame.groupby(group):
        if not isinstance(key,tuple):key=(key,)
        rows.append(dict(zip(group,key))|dict(attempts=len(z),evaluable=int(z.evaluable.sum()),
          mean_TV=float(z.total_variation.mean()),median_TV=float(z.total_variation.median()),p90_TV=float(z.total_variation.quantile(.9))))
    return pd.DataFrame(rows)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,default=DEFAULT);a=ap.parse_args();root=a.output
    protocol=json.loads((root/'protocol.json').read_text());completed=json.loads((root/'completed.json').read_text())
    challenge=json.loads((root/'erythroid_challenge/assessment.json').read_text())
    checks=[]
    def check(name,value):
        checks.append(dict(check=name,passed=bool(value)))
        if not value:raise AssertionError(name)
    for entry in protocol['input_files']+protocol['scripts']+protocol['preserved_figure']+completed['outputs']:
        verify(entry);check('unchanged: '+entry['path'],True)
    for name in ['selection','screen']:
        cp=json.loads((root/'erythroid_challenge/protocol.json').read_text());verify(cp[name]);check('challenge uses frozen '+name,True)
    for key in ['comparison','predictions','observations','script']:verify(challenge[key])
    selections=json.loads((root/'selection_locked.json').read_text());screen=json.loads((root/'screen_locked.json').read_text())
    check('external excluded from selection',selections['external_data_loaded'] is False and screen['external_data_loaded'] is False)
    ref=load_npz(RUN.SOURCE/'inputs/references.npz')
    for r in selections['folds']:
        groups=[set(ref['group'][r[name]]) for name in ['train_ids','inner_ids','test_ids']]
        check(f"{r['task']} fold {r['fold']} disjoint groups",all(not(groups[i]&groups[j]) for i,j in [(0,1),(0,2),(1,2)]))
        check(f"{r['task']} fold {r['fold']} train roles",set(ref['role'][r['train_ids']])=={'train'})
    inner=read(root/'source_data/inner_method_comparison.tsv')
    for task,method in selections['final_recipes'].items():
        check(task+' recipe chosen before external check',inner[inner.task.eq(task)].groupby('method',sort=False).mean_TV.mean().idxmin()==method)
    old=read(RUN.DEFAULT/'source_data/heldout_mixtures.tsv')
    new=read(root/'source_data/heldout_mixtures.tsv')
    old=old[old.method.isin(METHODS[:2])];new=new[new.method.eq(METHODS[2])]
    development=pd.concat([old,new],ignore_index=True)
    summary=mean_comparison(development,['task','method']);summary.insert(0,'cohort','Reused development folds')
    external_old=read(RUN.DEFAULT/'new_normal_holdout/source_data/method_comparison.tsv')
    external_new=read(root/'source_data/repeated_external_summary.tsv')
    external=pd.concat([external_old[external_old.method.isin(METHODS[:2])],external_new],ignore_index=True)
    external_summary=external.rename(columns={'model_resolution':'task'}).copy();external_summary.insert(0,'cohort','Repeated external adult blood; fine aggregated to broad')
    cord=read(root/'erythroid_challenge/comparison.tsv');cord_summary=cord.copy();cord_summary['cohort']='Independent cord-blood challenge';cord_summary['task']='broad'
    fields=['cohort','task','method','attempts','evaluable','mean_TV','median_TV','p90_TV']
    combined=pd.concat([summary[fields],external_summary[fields],cord_summary[fields]],ignore_index=True)
    save(root/'source_data/complete_comparison',combined)
    raw=read(root/'source_data/native_raw_estimates.tsv');display=read(root/'source_data/native_conservative_display.tsv')
    check('12 native sample projections',raw['sample'].nunique()==12)
    for (sample,task),z in raw.groupby(['sample','task']):
        values=z.raw_fraction.to_numpy();check(sample+' '+task+' fractions valid',np.isfinite(values).all() and values.min()>=-1e-8 and abs(values.sum()-1)<1e-7)
    for (sample,parent),z in display.groupby(['sample','parent']):
        original=raw[raw['sample'].eq(sample)&raw.task.eq('broad')&raw.cell_type.eq(parent)].raw_fraction.iloc[0]
        check(sample+' '+parent+' hierarchy conserves mass',abs(z.fraction.sum()-original)<1e-7)
    check('no clinical validation asserted',not raw.clinical_fraction_validated.any() and not display.clinical_fraction_validated.any())
    evidence=read(root/'source_data/evidence_screen.tsv')
    check('single-study erythroid not certified',not evidence[evidence.cell_type.eq('Erythroid progenitor')].development_screen_pass.any())
    prepared=json.loads((root/'erythroid_challenge/prepared.json').read_text());verify(prepared['source']);verify(prepared['output'])
    samples=read(root/'erythroid_challenge/samples.tsv')
    check('47 stringent profiles from seven identifiers',len(samples)==47 and samples.donor.nunique()==7)
    check('seven independent-cohort erythroid profiles',(samples.broad=='Erythroid progenitor').sum()==7)
    check('validation-only new cohort',prepared['training_used'] is False and prepared['model_selection_used'] is False)
    check('new cohort has no GSM overlap',not set(samples['sample'])&set(ref['id']))
    check('new cohort has no publication overlap',all(not v['publication_overlap'] for v in prepared['training_overlap_audit']))
    native=load_npz(RUN.SOURCE/'inputs/patients.npz');obs=load_npz(root/'erythroid_challenge/observations.npz');stats=load_npz(root/'models/broad_final.npz')
    counts={str(s):native['sites'][i,stats['ix']] for i,s in enumerate(native['samples'])}
    check('challenge uses no more CpGs than native observations',all(np.all(n<=counts[str(s)]) for n,s in zip(obs['n'],obs['sample'])))
    check('challenge fraction truth normalized',np.allclose(obs['y'].sum(1),1))
    check('challenge contains erythroid-positive truth',np.any(obs['y'][:,stats['classes'].tolist().index('Erythroid progenitor')]>=.1))
    # False positives are measured on true-zero mixtures, not inferred patients.
    eo=read(RUN.DEFAULT/'new_normal_holdout/source_data/heldout_predictions.tsv')
    en=read(root/'source_data/repeated_external_predictions.tsv')
    ex=pd.concat([eo[eo.method.isin(METHODS[:2])],en],ignore_index=True)
    erows=[]
    for (task,method),z in ex.groupby(['model_resolution','method']):
        z=z[z.evaluable & z['true_Erythroid progenitor'].eq(0)]
        erows.append(dict(cohort='Repeated external adult blood',model_resolution=task,method=method,negative_cases=len(z),
            erythroid_FPR_5pct=float((z['predicted_Erythroid progenitor']>.05).mean()),
            median_false_erythroid_fraction=float(z['predicted_Erythroid progenitor'].median())))
    erythroid=pd.DataFrame(erows);save(root/'source_data/repeated_external_erythroid',erythroid)
    # Seven donor identifiers, not thousands of pseudo-mixtures, are inferential units.
    cord_pred=read(root/'erythroid_challenge/predictions.tsv')
    donor=cord_pred.groupby(['donor','method']).total_variation.mean().unstack('method')
    paired=[]
    for comparator in METHODS[:2]:
        delta=donor[METHODS[2]]-donor[comparator]
        p=float(wilcoxon(delta,alternative='two-sided',method='exact').pvalue) if np.any(delta!=0) else 1.
        paired.append(dict(comparator=comparator,method=METHODS[2],unit='donor identifier',n=len(delta),
                          mean_paired_TV_difference=float(delta.mean()),two_sided_Wilcoxon_p=p,
                          corrected_for_multiple_comparisons=False,clinical_validation=False))
    save(root/'source_data/independent_donor_comparison',pd.DataFrame(paired))
    donor.reset_index().to_csv(root/'source_data/independent_donor_errors.csv',index=False)
    checks_out=dict(validated_at=now(),passed=all(r['passed'] for r in checks),checks=checks)
    write_json(root/'validation.json',checks_out)
    # Compact, reproducible scientific report. Keep failed approaches in source data.
    plt.rcParams.update({'font.size':11,'axes.titlesize':13,'axes.titleweight':'bold','axes.labelsize':11,
        'axes.labelcolor':'black','text.color':'black','xtick.color':'black','ytick.color':'black',
        'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42})
    pdf=root/'figures/Reference_correction_assessment.pdf'
    def bars(ax,table,value,labels=METHODS):
        vals=[float(table[table.method.eq(m)][value].iloc[0])*100 for m in labels]
        ax.barh(range(len(labels)),vals,color=[COLORS[m] for m in labels],height=.55)
        ax.set_yticks(range(len(labels)),[LABELS[m] for m in labels]);ax.invert_yaxis()
        ax.set_xlim(0,max(vals)*1.25 if max(vals)>0 else 1)
        if value in ['erythroid_FPR_5pct','erythroid_false_positive_rate_5pct','erythroid_sensitivity_at_5pct']:
            ax.set_xlim(0,112);ax.set_xticks([0,25,50,75,100])
        for i,v in enumerate(vals):ax.text(v+.5,i,f'{v:.1f}',va='center',fontweight='bold',color='black')
    with PdfPages(pdf) as book:
        fig,axes=plt.subplots(2,2,figsize=(13,8.8),layout='constrained')
        bars(axes[0,0],summary[summary.task.eq('broad')],'median_TV');axes[0,0].set_title('A  Broad lineage error: development');axes[0,0].set_xlabel('Median total-variation error (percentage points)')
        bars(axes[0,1],summary[summary.task.eq('fine')],'median_TV');axes[0,1].set_title('B  Fine subtype error: development');axes[0,1].set_xlabel('Median total-variation error (percentage points)')
        bars(axes[1,0],erythroid[erythroid.model_resolution.eq('broad')],'erythroid_FPR_5pct');axes[1,0].set_title('C  False erythroid calls: adult external check');axes[1,0].set_xlabel('True-zero mixtures assigned >5% erythroid (%)')
        bars(axes[1,1],cord,'median_TV');axes[1,1].set_title('D  Independent neonatal challenge');axes[1,1].set_xlabel('Median total-variation error (percentage points)')
        fig.suptitle('Reference correction: accuracy and false erythroid contributions',fontweight='bold',fontsize=17)
        book.savefig(fig);fig.savefig(root/'figures/Reference_correction_overview.png',dpi=160);plt.close(fig)
        fig,axes=plt.subplots(2,2,figsize=(13,9),layout='constrained')
        for m in METHODS:
            z=cord_pred[cord_pred.method.eq(m)&cord_pred.evaluable]
            truth=z['true_Erythroid progenitor'];pred=z['predicted_Erythroid progenitor']
            bins=np.array([0,.025,.075,.15,.3,.6,1.00001]);inds=np.digitize(truth,bins)-1
            xx=[];yy=[]
            for i in range(len(bins)-1):
                mask=inds==i
                if mask.any():xx.append(truth[mask].mean()*100);yy.append(pred[mask].mean()*100)
            axes[0,0].plot(xx,yy,'o-',label=LABELS[m],color=COLORS[m],lw=2.2,ms=6)
        axes[0,0].plot([0,100],[0,100],color='grey',ls='--',lw=1.3);axes[0,0].legend(fontsize=10)
        axes[0,0].set(xlabel='True erythroid fraction (%)',ylabel='Mean predicted erythroid fraction (%)',title='E  Recovery of real erythroid signal')
        bars(axes[0,1],cord,'erythroid_false_positive_rate_5pct');axes[0,1].set_title('F  Neonatal erythroid-negative mixtures');axes[0,1].set_xlabel('False erythroid calls above 5% (%)')
        bars(axes[1,0],cord,'erythroid_sensitivity_at_5pct');axes[1,0].set_title('G  Detection when true erythroid ≥10%');axes[1,0].set_xlabel('Mixtures assigned >5% erythroid (%)')
        x=np.arange(len(METHODS))
        for _,row in donor.iterrows():axes[1,1].plot(x,row[METHODS].to_numpy()*100,color='#808080',alpha=.55,lw=1)
        for k,m in enumerate(METHODS):axes[1,1].scatter(np.full(len(donor),k),donor[m]*100,color=COLORS[m],s=42,zorder=3)
        axes[1,1].set_xticks(x,[LABELS[m].replace(' + ',' +\n').replace('Study-aware ','Study-aware\n') for m in METHODS],fontsize=10)
        axes[1,1].set(ylabel='Mean total-variation error (percentage points)',title='H  Paired performance across seven donors')
        fig.suptitle('Independent cord-blood challenge: seven erythroid-positive profiles',fontweight='bold',fontsize=16)
        book.savefig(fig);plt.close(fig)
        fine=evidence[evidence.task.eq('fine')].copy()
        fig,axes=plt.subplots(1,2,figsize=(13,8.5),gridspec_kw={'width_ratios':[1.35,1]},layout='constrained')
        cells=fine.cell_type.tolist();criteria=np.column_stack([fine.reference_studies>=2,fine.positive_folds>=2,
            fine.positive_MAE.le(.1),fine.inner_calibrated_FPR.le(.1),fine.sensitivity_true_fraction_ge_10pct.ge(.8)])
        from matplotlib.colors import ListedColormap
        axes[0].imshow(criteria,aspect='auto',cmap=ListedColormap(['#D4D6D8','#368167']),vmin=0,vmax=1)
        axes[0].set_yticks(range(len(cells)),cells);axes[0].set_xticks(range(5),['≥2 reference\nstudies','≥2 positive\nfolds','MAE\n≤10 pp','Screen FPR\n≤10%','Sensitivity\n≥80%'],fontsize=9)
        axes[0].set_title('I  Evidence required for each fine annotation')
        for i in range(len(cells)):
            for j in range(5):axes[0].text(j,i,'✓' if criteria[i,j] else '–',ha='center',va='center',fontweight='bold',color='black')
        axes[1].barh(range(len(cells)),fine.reference_studies,color='#2879A3',height=.6)
        axes[1].set_yticks(range(len(cells)),['']*len(cells));axes[1].invert_yaxis();axes[1].set_ylim(len(cells)-.5,-.5)
        axes[1].set_xlabel('Independent reference studies in fitting data');axes[1].set_title('J  Reference support')
        for i,v in enumerate(fine.reference_studies):axes[1].text(v+.06,i,str(v),va='center',fontweight='bold')
        axes[1].set_xlim(0,max(fine.reference_studies)+.6)
        fig.suptitle('Fine labels remain conditional on evidence; unresolved mass is retained',fontsize=16,fontweight='bold')
        book.savefig(fig);plt.close(fig)
        text=(
            'Reference correction assessment\n\n'
            'A–B: Normal-reference mixtures evaluated at all 12 native coverage patterns in the reused development folds. '
            'Missing reference classes, insufficient observed evidence and numerical failures remain in the denominator with error 1. '
            'Six corrections were compared only in inner validation; the final reference model was selected before external assessment. '
            'The study dictionary keeps one profile per cell class and study, fits nonnegative coefficients summing to one, then sums them within class. '
            'Missing study-specific marker values borrow the fitting-class mean; the borrowed fraction is recorded.\n\n'
            'C: The previously examined GSE166844 adult sorted-cell cohort is a repeated external check, not an untouched test. '
            'True erythroid fraction is zero in these synthetic mixtures. This cohort contains twins; repeated masks and individuals are not independent biological replicates.\n\n'
            'D–H: Validation-only GSE68456 provides 47 deposited stringent-FACS profiles from seven individual identifiers, including seven nucleated-red-cell profiles. '
            'The published design describes 48 stringent profiles; the missing deposited profile is not imputed. All 15 standard-FACS profiles were excluded. '
            'Deposited normalized array beta values passing detection P <0.05 were mapped once per unique CpG to the existing hg38 regions. '
            'Neonatal nucleated-red-cell truth is compared with the broad adult erythroid-progenitor reference; this is a domain-shift challenge, not adult marrow validation. '
            'Model selection, feature selection and empirical screening thresholds were frozen before examining these beta values. '
            'E shows mean prediction within predefined truth-fraction bins; F and G use the same 5% detection threshold for all models. '
            'H averages all synthetic mixtures and coverage masks within each donor. Paired two-sided Wilcoxon tests use these seven donor summaries, without multiple-testing correction.\n\n'
            'I–J: Green criteria pass development screening; grey criteria fail or lack evidence. A fine estimate requires ≥30 positive cases, ≥2 positive folds, '
            '≥2 fitting studies, positive-fraction MAE ≤10 percentage points, negative-control false-positive rate ≤10%, and sensitivity ≥80% for true fractions ≥10%. '
            'The negative-control threshold is the 95th percentile with a 5% minimum, assessed with inner-calibrated thresholds in outer folds. '
            'It is an empirical screening rule, not a clinically validated detection limit. Final thresholds use only development negatives. '
            'Unsupported fine allocations are represented as unresolved within the parent lineage; raw estimates remain available. '
            'A fraction below threshold is not proof that the cell type is absent.\n\n'
            'All proportions are exploratory normal-reference DNA allocations. Neither this experiment nor the previous neural comparison establishes clinical cell fractions, '
            'AML blast percentages, independent-read accuracy, additional CpG recovery or single-cell resolution. Figure 4 is unchanged.\n\n'
            'Marker-selection rationale: Guo & Teschendorff, Communications Biology (2026), doi:10.1038/s42003-026-09745-1. '
            'The simple minimum–maximum gap comparator used here is not the full EpiDISH GSS pipeline. '
            'Detection-limit context: Bell-Glenn et al., Epigenomics (2023), doi:10.2217/epi-2023-0006. '
            'Neonatal challenge: GSE68456, PMID 26366232.\n'
        )
        (root/'figures/Reference_correction_legend.txt').write_text(text)
        fig=plt.figure(figsize=(8.3,11.7));lines=[]
        for paragraph in text.split('\n'):lines.extend(textwrap.wrap(paragraph,width=106) or [''])
        fig.text(.07,.96,'\n'.join(lines),va='top',fontsize=9.4,linespacing=1.35);book.savefig(fig);plt.close(fig)
    overall_summary=combined.to_string(index=False)
    supported=evidence[evidence.development_screen_pass][['task','cell_type']].to_string(index=False)
    (root/'comparison_summary.txt').write_text(overall_summary+'\n\nRepeated external erythroid errors:\n'+erythroid.to_string(index=False)+
        '\n\nIndependent neonatal challenge:\n'+cord.to_string(index=False)+'\n\nDevelopment-supported labels:\n'+supported+
        '\n\nNo automatic Figure 4 promotion. Fine subtype truth is absent from both external cohorts.\n')
    write_json(root/'provenance/report.json',dict(created_at=now(),script=stamp(__file__),validation=stamp(root/'validation.json'),
       report=stamp(pdf),comparison=stamp(root/'source_data/complete_comparison.csv'),figure_promoted=False))
    print('Validation checks passed:',len(checks));print(combined.to_string(index=False));print(erythroid.to_string(index=False));print(cord.to_string(index=False))

if __name__=='__main__':main()
