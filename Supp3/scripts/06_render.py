"""Render the method comparison and its companion figure on detection and mixture error."""
import argparse
import hashlib
import html
import json
import os
import tempfile
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

from method_art import SHORT
HERE=Path(__file__).resolve()
PAPER=HERE.parents[2]
sys.path.insert(0,str(PAPER/'Fig4/read_attention'))
import reference_refit
from score import FULL,EXTERNAL,UNSEEN,CONSENSUS
from benchmark_figures import ACRONYMS, CLASS_PANELS, blood_shortlist, cns_comparison, companion_directory, export_figure
from input_workflow import PAGE_HEIGHT, PAGE_WIDTH, area, label, training_design, workflow_examples, diagram_inputs
import model_diagrams as art
from run_settings.paper_figures.supplement_style import (
    FONT, INK, MUTED, RULE, TEAL, RUST, PURPLE, HEAT, brace, key, text_color,
)
from learning_curves import read_histories
import detection_figure
import transformer_results as followup
W=PAGE_WIDTH/72
H=W*PAGE_HEIGHT/PAGE_WIDTH
DPI=350
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,'svg.fonttype':'none',
                     'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,'text.color':INK,
                     'figure.facecolor':'white','savefig.facecolor':'white','axes.linewidth':.65})
def stamp(path):
    path=Path(path).resolve()
    with path.open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
    return dict(path=str(path),bytes=path.stat().st_size,sha256=h)


BOUNDS = dict(A=[0,0,648,325], B=[0,325,648,530], C=[0,530,648,751], D=[0,751,648,886])
CALIBRATION = PAPER / 'analyses/eb50_calibration/source_data/performance.tsv'
NAMES = {
    'encoder_decoder':'Encoder–decoder', 'BRM':'Bayesian read mixture',
    'NNLS_reproducible':'Stable-marker NNLS', 'NNLS_incumbent':'Original NNLS',
    'bulk_vae':'Bulk variational autoencoder', 'blood_region_transformer':'Cross-attention',
    'shrunk_consensus':'Four-model average', CONSENSUS:'Equal-weight average',
    'EB50_temperature':'Temperature scaling',
}


def heading(ax,panel,title):
    y=BOUNDS[panel][1]
    label(ax,6,y+11,panel,14.5,weight='bold',gid='panel-'+panel)
    label(ax,26,y+11,title,11.5,weight='bold')
    ax.plot([6,642],[y+22]*2,c=RULE,lw=.72,solid_capstyle='butt',gid='rule-'+panel)


def design_panel(fig,d,example,features):
    ax=fig.add_axes([0,0,1,1],xlim=(0,PAGE_WIDTH),ylim=(PAGE_HEIGHT,0))
    ax.set_axis_off()
    heading(ax,'A','Estimating blood cell fractions from sparse methylation profiles')
    art.design(ax,d,example,features)
    return ax


def curves(fig,canvas,traces,displayed,features):
    heading(canvas,'B','Neural network training')
    charts=[]
    for method in displayed:
        for stage,metric,title in [('model_fit','training_loss','Training loss'),
                ('inner_tuning','training_loss','Tuning loss'),
                ('inner_tuning','validation_error_pp','Validation error (pp)')]:
            data=traces[traces.method.eq(method)&traces.stage.eq(stage)&traces.metric.eq(metric)]
            if not data.empty:
                charts.append((method,stage,metric,title,data))
    y=BOUNDS['B'][1]
    canvas.plot([453,470],[y+11]*2,color=INK,lw=1.25)
    label(canvas,475,y+11,'Final fit',8.8)
    canvas.add_patch(Rectangle((521,y+7),16,8,fc='#dde4e6',ec='#acbcc1',lw=.5))
    label(canvas,542,y+11,'Range across folds',8.8)
    art.training_schemes(canvas,features,y+25)
    assert [c[0] for c in charts]==['encoder_decoder']*3+['bulk_vae','blood_region_transformer']
    tracks=[(6,114),(120,114),(234,114),(348,147),(495,147)]
    colors=[TEAL]*3+[RUST,PURPLE]
    for i,(method,stage,metric,title,data) in enumerate(charts):
        final=data[data.partition.eq('final')].sort_values('epoch')
        folds=data[data.partition.ne('final')].groupby('epoch').value.agg(['min','max'])
        key=f'{method}-{stage}-{metric}'
        left,step=tracks[i]
        x=left+24
        width=step-32
        a=fig.add_axes(area(x,y+120,width,52))
        a.set_gid('curve-'+key)
        a.fill_between(folds.index,folds['min'],folds['max'],fc='#dde4e6',ec='#acbcc1',lw=.5).set_gid('fold-range-'+key)
        a.plot(final.epoch,final.value,c=colors[i],lw=1.42)[0].set_gid('trace-'+key)
        a.plot(final.epoch.iloc[-1],final.value.iloc[-1],'o',ms=2.7,c=colors[i],clip_on=False)
        label(canvas,x+width/2-5,y+107,title,8.45,weight='bold',align='center')
        pad=max(.015,(data.value.max()-data.value.min())*.09)
        a.set_ylim(data.value.min()-pad,data.value.max()+pad)
        end=int(data.epoch.max())
        a.set_xlim(1,end)
        a.set_xticks([1,end//2,end])
        a.locator_params(axis='y',nbins=3)
        a.spines[['top','right']].set_visible(False)
        a.tick_params(length=2.3,pad=2,labelsize=7.5,width=.6)
    label(canvas,324,y+196,'Training epoch',9.1,weight='bold',align='center')


def score_cell(ax,x,y,width,h,v,field,tag,bold):
    f1=field=='macro_f1'
    # Both metrics use S4's scale with darker fills for better performance.
    fill=HEAT(float(v if f1 else 1-v/100))
    ax.add_patch(Rectangle((x,y-h/2),width,h,facecolor=fill,ec='white',lw=.6))
    label(ax,x+width/2,y,f'{v:.3f}' if f1 else f'{v:.2f}',9.0,
          weight='bold' if bold else 'normal',align='center',color=text_color(fill),gid=tag)


def score_keys(ax, y):
    # The endpoints are shared by both tables. Error is in percentage points.
    for x, title, low, high in [(363,'Macro F1','0','1'), (542,'Error (pp)','100','0')]:
        label(ax,x-27,y,title,8.6,weight='bold',align='right')
        label(ax,x-5,y,low,8.3,align='right')
        key(ax,x,y-3.4,84,6.8)
        label(ax,x+89,y,high,8.3)


def frame(ax, x, y, width, height):
    ax.add_patch(Rectangle((x,y),width,height,facecolor='none',edgecolor=INK,lw=.72,zorder=2))


def selected_method(ax, x, y):
    ax.plot(x,y,'o',color=TEAL,ms=4.8,mec='none')


def blood_scores(ax,summary,decision,displayed):
    heading(ax,'C','Blood cell detection and fraction error')
    d=summary[summary.panel.eq(FULL)]
    values=pd.concat([d,pd.read_table(CALIBRATION).query("method=='EB50_temperature'")])
    tab=values.set_index(['method','partition'])
    tests=['outer_pooled', EXTERNAL, UNSEEN]
    methods=[m for m in displayed if m!=decision['blood']]+[decision['blood'],'EB50_temperature']
    top=BOUNDS['C'][1]
    score_keys(ax,top+11)
    for j,(field,title) in enumerate([('macro_f1','Macro F1 ↑'),('mean_TV_pp','Mean fraction error (pp) ↓')]):
        x=236+j*205
        label(ax,x+99,top+32.5,title,9.6,weight='bold',align='center')
        brace(ax,ax.transData,x+1,x+197,top+42,-2.25,lw=.62)
        frame(ax,x,top+76,198,17*len(methods))
        for k,(test,t) in enumerate(zip(tests,('Three folds','GSE35069','GSE184269'))):
            row=tab.loc[(decision['blood'],test)]
            label(ax,x+33+66*k,top+53,t,8.6,weight='bold',align='center')
            label(ax,x+33+66*k,top+66,f"{int(row.mixtures):,}",8.4,align='center',gid=f'dataset-{k}-mixtures' if j==0 else None)
        for i,m in enumerate(methods):
            y=top+84.5+i*17
            chosen=m==decision['blood']
            if j==0:
                if chosen:
                    selected_method(ax,10,y)
                label(ax,18,y,NAMES[m],9.1,weight='bold' if chosen else 'normal')
                label(ax,224,y,ACRONYMS.get(m,'Tuned EB50'),8.7,align='right',weight='bold' if chosen else 'normal',
                      gid='blood-abbr-'+m if m!='EB50_temperature' else 'tuned-method')
            for k,test in enumerate(tests):
                score_cell(ax,x+66*k,y,66,17,tab.at[(m,test),field],field,f'blood-{field}-{test}-{m}-value',chosen)
    label(ax,18,top+53,'Method',9.2,weight='bold')
    ax.plot([6,230],[top+76+len(methods)*17]*2,c=INK,lw=.55)
    label(ax,224,top+66,'Mixtures',8.4,align='right',color=MUTED)
    ax.plot([6,230],[top+75]*2,c=INK,lw=.62)


def brain_scores(ax,summary,decision):
    heading(ax,'D','Brain cell fractions in simulated mixtures')
    top=BOUNDS['D'][1]
    selected_method(ax,551,top+11)
    label(ax,559,top+11,'Figure 4 method',8.8,weight='bold')
    table=summary.set_index(['panel','partition','method'])
    for x,t in [(10,'Reference atlas'),(120,'Cell types'),(185,'Mixtures'),(253,'Method')]:
        label(ax,x,top+34,t,9.1,weight='bold',align='left' if x in (10,253) else 'center')
    for i,t in enumerate(['Macro F1 ↑','Error (pp) ↓']):
        x=441+99*i
        label(ax,x+49.5,top+34.5,t,9.4,weight='bold',align='center')
    frame(ax,441,top+45,198,80)
    ax.plot([441,639],[top+85]*2,c='white',lw=1.3)
    for k,(atlas,key) in enumerate([('Tian','Tian7'),('Zhou','Zhou38')]):
        bottom=top+65+40*k
        methods=cns_comparison(decision['CNS'],decision['CNS_development_mean_TV_pp'])
        rows=[table.loc[('CNS · '+key,'within_atlas_evaluation',m)] for m in methods]
        assert len({(r.mixtures,r.classes_tested) for r in rows})==1
        ax.plot([6,434],[bottom-20]*2,c=INK,lw=.47)
        label(ax,10,bottom,atlas,9.8,weight='bold')
        label(ax,120,bottom,int(rows[0].classes_tested),9.4,align='center',gid='atlas-count-'+key)
        label(ax,185,bottom,f"{int(rows[0].mixtures):,}",9.4,align='center',gid=f'dataset-{3+k}-mixtures')
        for j,(method,row) in enumerate(zip(methods,rows)):
            y=bottom-10+20*j
            selected=method==decision['CNS']
            if selected:
                selected_method(ax,245,y)
            label(ax,253,y,{'NNLS_depth':'Depth-weighted NNLS','QP_simplex':'Constrained least squares'}[method],
                  9.1,weight='bold' if selected else 'normal',gid=f'brain-{key}-{method}')
            for col,field in enumerate(['macro_f1','mean_TV_pp']):
                score_cell(ax,441+col*99,y,99,20,row[field],field,f'atlas-{key}-{method}-{field}-value',selected)
    ax.plot([6,434],[top+125]*2,color=INK,lw=.49)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--paper',type=Path,default=PAPER);p.add_argument('--output',type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--supp3-only',action='store_true',help='Revise S3 using an existing, verified S4.')
    mode.add_argument('--supp4-only',action='store_true',help='Revise S4 and verify that S3 reproduces its published image.')
    args=p.parse_args();paper=args.paper.resolve();out=(args.output or paper/'Supp3').resolve()
    r=paper/'Fig4/read_attention';base=r/'source_data';run=paper/'Fig4/blood_strategies/run_20261128';cns=paper/'Fig4/cns_fine'
    for d in ['legends','provenance']:(out/d).mkdir(parents=True,exist_ok=True)
    summary=pd.read_csv(base/'performance.tsv',sep='\t');history=pd.read_csv(base/'training_history.tsv',sep='\t')
    decision=json.loads((base/'decision.json').read_text());routes=pd.read_csv(base/'cohort_assignments.tsv',sep='\t')
    display=json.loads((paper/'Fig4/provenance/blood_model_display.json').read_text())
    if decision['blood']!=display['adopted_method'] or decision['CNS']!=json.loads((cns/'validation.json').read_text())['method']:
        raise ValueError('Plots and clinical selections disagree')
    companion = companion_directory(out)
    per_type = pd.read_csv(base/'per_type.tsv', sep='\t')
    summary, per_type = followup.append_benchmarks(paper, summary, per_type)
    scores4, types4 = detection_figure.detection_data(summary, per_type, decision)
    if args.supp4_only:
        previous = json.loads((out/'provenance/rendering.json').read_text())
        for item in previous['outputs']:
            if stamp(item['path']) != item:
                raise ValueError('Existing S3 exports do not match the rendering record')
    if args.supp3_only:
        previous = json.loads((out/'provenance/rendering.json').read_text())
        saved = previous['supp4']
        if Path(saved['directory']) != companion or not all(stamp(item['path']) == item for item in saved['outputs']):
            raise ValueError('Existing S4 exports do not match the rendering record')
        companion_files = [Path(item['path']) for item in saved['outputs']]
        pd.testing.assert_frame_equal(pd.read_csv(companion/'Supplementary_Table_Figure_S4.csv'), scores4,
                                      check_dtype=False, rtol=1e-10, atol=1e-10)
    displayed = [m for m in blood_shortlist(summary, decision) if m in NAMES and m != "shrunk_consensus"]
    design, design_sources = training_design(paper, run, routes, decision, displayed)
    traces = read_histories(paper, run, history, displayed)
    trace_file = out / 'source_data/panel_B_learning_curves.tsv'
    trace_file.parent.mkdir(exist_ok=True)
    traces.to_csv(trace_file, index=False, sep='\t', float_format='%.12g')
    example, matrix, example_sources, blood_predictions = workflow_examples(paper, run, design)
    features, artwork_sources = diagram_inputs(paper,run,design,example)
    with plt.rc_context({'font.family':FONT,'text.color':INK,
                         'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK}):
        fig=plt.figure(figsize=(W,H))
        canvas=design_panel(fig,design,example,features)
        curves(fig,canvas,traces,displayed,features)
        blood_scores(canvas,summary,decision,displayed)
        brain_scores(canvas,summary,decision)
        stem = out / 'Supplementary_Figure_3'
        if args.supp4_only:
            from PIL import Image, ImageChops
            with tempfile.TemporaryDirectory() as tmp:
                proof = Path(tmp)/'s3.png'
                fig.savefig(proof, dpi=DPI)
                with Image.open(proof) as new, Image.open(stem.with_suffix('.png')) as old:
                    if new.size != old.size or ImageChops.difference(new.convert('RGB'),old.convert('RGB')).getbbox():
                        raise ValueError('S3 changed visually. A full supplement build is required.')
            plt.close(fig)
            files = [stem.with_suffix('.'+ext) for ext in ('pdf','svg','png')]
        else:
            files = export_figure(fig,stem,DPI)
    files.append(trace_file)
    if not args.supp3_only:
        curves4 = detection_figure.threshold_curves(scores4, blood_predictions, cns/'source_data')
        companion_files = detection_figure.render(companion,scores4,types4,curves4,DPI)
    table=out/'Supplementary_Table_Figure_S3.csv'
    summary.insert(3,'method_label',summary.method.map(SHORT))
    summary.insert(4,'method_acronym',summary.method.map(ACRONYMS))
    if summary[['method_label','method_acronym']].isna().any().any():raise ValueError('Missing legend for a compared method')
    summary.to_csv(table,index=False,float_format='%.12g')
    cap=out/'legends/Supplementary_Figure_3_caption.txt'
    caption=[
        "Supplementary Figure 3. Cell-fraction estimates in mixtures of known composition. "
        f"(A) Each of the {design['profiles']} profiles records DNA methylation across genomic regions in one sorted blood or marrow cell population. "
        f"The {design['studies']} studies cover {design['blood_types']} blood cell types. Profiles were grouped by donor ({design['donor_groups']} groups) or kept together by study ({design['study_blocks']} studies). "
        f"Of these {design['groups']} groups, {design['outer_groups']} entered three-fold cross-validation and {design['auxiliary_groups']} supplied additional fitting profiles only. Markers were selected within each training split. "
        "For each simulated sample, we assigned the selected cell types DNA fractions summing to 100%. We sampled the cell of origin of each read according to those fractions. "
        f"Reference profiles supplied methylation probabilities. Coverage maps from {design['coverage_masks']} clinical nanopore libraries supplied the covered regions, CpG counts and estimated read depth. "
        "The encoder–decoder (ED) estimates each subtype fraction by multiplying its lineage fraction by its share within the lineage. "
        "The Bayesian read mixture (BRM) fits modified and total CpG counts to cell-type profiles. Filled dots mark modified calls in three example regions. "
        "Teal and rust bars show the 17 ED and BRM estimates, respectively. EB50 averages ED and BRM per type. Stacked bars show the GSE184269 mixture nearest the median error. Percentages refer to naïve CD8 T cells. "
        "(B) ED reconstructs methylation from reference profiles and a learned correction. The bulk variational autoencoder (bVAE) uses ED, least-squares estimates and four summary features. "
        "Cross-attention (XAttn) links cell-type queries to observed regions. Numbers give layer sizes. Lines show final fits and gray bands span three outer folds. Loss scales differ. "
        "(C) Three grouped folds and GSE35069 informed selection. The 576 test mixtures used six held-out GSE184269 donors, separate from inner validation in A. Macro F1 averages cell-type F1 at a 5% detection threshold over 14, four and five represented types, respectively. "
        "Fraction error in percentage points (pp) is half the summed absolute error across all 17 types. Tuning rescales both components before averaging. "
        "(D) Brain mixtures combined cell-type methylation profiles at known DNA fractions within each atlas. Both methods weight by depth. The constrained fit enforces a unit sum during fitting. Nonnegative least squares (NNLS) estimates are normalized afterward. "
        "Teal dots and bold labels mark the methods used in Figure 4. In both tables darker shading indicates higher F1 or lower error. Supplementary Figure 4 reports detection counts."
    ]
    cap.write_text(caption[0]+'\n')
    links={'Supplementary_Figure_3.pdf':'Single-page PDF','Supplementary_Figure_3.svg':'Vector figure','../Supplementary_Tables/Supp_Table9.csv':'Method scores (Supplementary Table 9)',
           '../Fig4/read_attention/source_data/per_type.tsv':'Scores by cell type','../Fig4/read_attention/source_data/performance_by_seed.tsv':'Scores by seed',
           'source_data/panel_B_learning_curves.tsv':'Measured learning curves (panel B)','../Fig4/read_attention/source_data/training_history.tsv':'Additional benchmark training histories','../Fig4/read_attention/source_data/cohort_assignments.tsv':'Cohort assignments',
           '../Fig4/read_attention/source_data/blood_ensemble_weights.tsv':'Ensemble weights','../Fig4/read_attention/source_data/blood_ensemble_scores.tsv':'Paired error differences','../Fig4/Figure_4.pdf':'Figure 4',
           '../Fig4/read_attention/source_data/blood_clinical_consensus.tsv':'Clinical blood fraction matrix',
           '../Fig4/source_data/blood_model_update/cell_palette.tsv':'Cell-type order and colors',
           os.path.relpath(reference_refit.result_path(run/'predictions'/f'final__{UNSEEN}__read.npz'),out):'Held-out mixture source'}
    for item, link_text in ((companion_files[0], 'Supplementary Figure 4'), (companion_files[-2], 'Detection counts and scores'),
                        (companion_files[-1], 'Supplementary Figure 4 legend')):
        links[os.path.relpath(item, out)] = link_text
    page=out/'index.html'
    page.write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Supplementary Figure 3</title><style>body{max-width:1100px;margin:24px auto;padding:0 16px;font:16px/1.5 system-ui;color:#182d37}nav a{margin-right:14px}img{width:100%;height:auto}a{color:#145e79}</style><h1>Supplementary Figure 3</h1><nav>'+''.join(f'<a href="{u}">{name}</a> ' for u,name in links.items())+'</nav><img src="Supplementary_Figure_3.svg" alt="Methylation inputs, encoder and Bayesian estimates for the same held-out mixture, learning curves and independent blood and brain benchmarks.">'+''.join('<p>'+html.escape(x)+'</p>' for x in caption)+'</html>\n')
    files.extend([table,cap,page])
    inputs=json.loads(reference_refit.result_path(run/'provenance/inputs.json').read_text())
    paths=[base/k for k in ['performance.tsv','per_type.tsv','performance_by_seed.tsv','decision.json','training_history.tsv',
                             'cohort_assignments.tsv','blood_clinical_consensus.tsv','blood_ensemble_weights.tsv','blood_ensemble_scores.tsv']]
    paths.extend([CALIBRATION, r/'reference_refit.py', *reference_refit.evidence(), *design_sources, *example_sources, *artwork_sources, HERE.with_name('model_diagrams.py'), HERE.with_name('input_workflow.py'),
                  cns/'source_data/Tian7_benchmark.npz',cns/'source_data/Zhou38_benchmark.npz'])
    follow = followup.experiment(paper)
    paths.extend([HERE.with_name('transformer_results.py'), follow/'protocol.json', follow/'syto_protocol.json',follow/'model_lock.json', follow/'results/decision.json', *sorted((follow/'results').glob('*.npz')), *sorted((follow/'molecular').glob('fold*.npz')), *sorted((follow/'models').glob('*/seed_*.json'))])
    paths.extend(paper / raw for raw in traces.source.unique())
    paths.extend([cns/'validation.json',cns/'source_data/nnls_selection.json',r/'native_protocol.json',r/'protocol.json',
                  r/'cohort_policy.json',r/'ensemble_protocol.json',r/'blood_ensembles.py',HERE.with_name('method_art.py'),
                  HERE.with_name('benchmark_figures.py'),HERE.with_name('learning_curves.py'),HERE.with_name('detection_figure.py'),
                  PAPER/'run_settings/paper_figures/supplement_style.py'])
    record=dict(completed_at=datetime.now(timezone.utc).isoformat(),script=stamp(HERE),run=str(run),adopted=decision['blood'],
                brain_method=decision['CNS'],figure4_display_state='adopted_displayed',patient_inputs=inputs['patients'],
                references=inputs['references'],pages=1,panels=list('ABCD'),canvas_inches=[W,H],png_dpi=DPI,
                supp4=dict(directory=str(companion),pages=1,panels=list('ABCD'),canvas_inches=list(detection_figure.SIZE),
                           style_reference=detection_figure.STYLE_REFERENCE,
                           png_dpi=DPI,outputs=[stamp(f) for f in companion_files]),
                records=len(summary),refits_during_rendering=False,clinical_accuracy_validated=False,biological_accuracy_validated=False,
                training_design=design, blood_results_shortlist=displayed, benchmark_example=example,
                clinical_matrix={'samples':matrix.index.tolist(),'cell_types':matrix.columns.tolist()},
                style_references=art.REFERENCES,inputs=[stamp(f) for f in dict.fromkeys(paths)],outputs=[stamp(f) for f in files])
    (out/'provenance/rendering.json').write_text(json.dumps(record,indent=2)+'\n')
    (out/'provenance/panels.json').write_text(json.dumps(BOUNDS, indent=2)+'\n')
    print(('Rendered Supplementary Figure 3 and verified the existing Supplementary Figure 4.'
           if args.supp3_only else 'Rendered Supplementary Figure 4 and verified the existing S3 image.'
           if args.supp4_only else 'Rendered Supplementary Figures 3 and 4, one page each.'),
          len(summary), 'benchmark scores.')


if __name__ == "__main__":
    import subprocess, sys
    main()
    outputs = ["Supp4"] if "--supp4-only" in sys.argv else ["Supp3"] if "--supp3-only" in sys.argv else ["Supp3", "Supp4"]
    subprocess.run(["bash", str(Path(__file__).resolve().parents[2] / "run_settings/paper_figures/export.sh"), *outputs], check=True)
