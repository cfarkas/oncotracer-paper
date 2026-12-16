"""Draw the detection benchmarks for Supplementary Figure 4 from frozen predictions."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path as MplPath

from benchmark_figures import ACRONYMS, ATLAS_TEST, cns_comparison, export_figure, leading_methods
from method_art import SHORT
import reference_refit
from score import FULL, UNSEEN, rate

# The reference bitmap is 757 by 317. All marks in the manuscript are drawn as vectors.
SIZE = (11.6, 11.6 * 317 / 757)
STYLE_REFERENCE = 'https://pmc-oa-opendata.s3.amazonaws.com/PMC6829122.1/3691f2.jpg'
EXPERIMENTS = (
    ('blood', 'Held-out blood donors', FULL, UNSEEN, 'blood'),
    ('tian', 'Tian brain atlas', 'CNS · Tian7', ATLAS_TEST, 'CNS'),
    ('zhou', 'Zhou brain atlas', 'CNS · Zhou38', ATLAS_TEST, 'CNS'),
)
NAMES = {'blood': 'Blood', 'tian': 'Tian', 'zhou': 'Zhou'}
COLOURS = {'blood': '#176d86', 'tian': '#a43d20', 'zhou': '#5e418b'}
SHAPES = {'blood': 'o', 'tian': 's', 'zhou': '^'}
INK = '#14191d'
GRAY = '#626d73'
CMAP = colors.LinearSegmentedColormap.from_list(
    'teal_indigo', ['#f3faf4', '#b7e6d5', '#68c9bc', '#299bad', '#3965a1', '#422564'])
COUNTS = ('true_positive', 'false_negative', 'false_positive', 'true_negative')
MEASURES = (
    ('precision', 'Precision'), ('recall', 'Recall'), ('specificity', 'Specificity'),
    ('type_balanced_recall', 'Type-balanced recall'), ('balanced_accuracy', 'Balanced accuracy'),
    ('micro_f1', 'Pooled F1'), ('macro_f1', 'Macro F1'),
)
CALL_CUTOFFS = (1, 2, 3, 5, 7.5, 10, 15, 20)
POSITIVE = .05


def detection_data(summary, cells, decision):
    """Compare the selected methods with alternatives on the same mixtures."""
    candidates = {m for m in summary.loc[summary.panel.eq(FULL), 'method'] if m.startswith('NNLS_')}
    blood_baseline = leading_methods(summary, FULL, candidates - {decision['blood']})[0]
    records, details = [], []
    for key, label, dataset, partition, cohort in EXPERIMENTS:
        chosen = decision[cohort]
        subset = summary[summary.panel.eq(dataset) & summary.partition.eq(partition)]
        if cohort == 'blood':
            baseline = blood_baseline
        else:
            _, baseline = cns_comparison(chosen, subset.method.values)
        methods = [('selected', chosen), ('comparison', baseline)]
        if cohort == 'blood':
            methods.extend((role, m) for role, m in [('challenger', 'encoder_decoder'), ('dots', 'NNLS_incumbent')]
                           if m not in (chosen, baseline))
        for role, method in methods:
            match = dict(panel=dataset, partition=partition, method=method)
            row = subset[subset.method.eq(method)].squeeze(axis=0)
            ct = cells[(cells[list(match)] == pd.Series(match)).all(axis=1)].copy()
            if (not isinstance(row, pd.Series) or ct.cell_type.duplicated().any() or len(ct) != row.classes_tested
                    or not ct[list(COUNTS)].sum(axis=1).eq(row.mixtures).all()):
                raise ValueError(f'Incomplete detection counts for {dataset}, {method}')
            tp, fn, fp, tn = [ct[name].to_numpy(dtype=int) for name in COUNTS]
            present = tp + fn > 0
            if not np.array_equal(tp + fn, ct.positives):
                raise ValueError(f'Known positives disagree for {dataset}, {method}')
            fit_key = key if role == 'selected' else key + '_' + role
            meta = dict(key=fit_key, label=label, **match, benchmark=key, role=role)
            by_type = ct[['cell_type', 'positives', *COUNTS]].assign(
                **meta, precision=rate(tp, tp + fp), recall=rate(tp, tp + fn),
                specificity=rate(tn, tn + fp), f1=np.where(present, rate(2*tp, 2*tp + fp + fn), np.nan))
            details.append(by_type)
            tp, fn, fp, tn = (int(ct[k].sum()) for k in COUNTS)
            recall, specificity = rate(tp, tp + fn).item(), rate(tn, tn + fp).item()
            rec = dict(**meta, mixtures=int(row.mixtures), types=len(ct), positive_types=int(present.sum()),
                       true_positive=tp, false_negative=fn, false_positive=fp, true_negative=tn,
                       precision=rate(tp, tp + fp).item(), recall=recall, specificity=specificity,
                       type_balanced_recall=by_type.recall.mean(), balanced_accuracy=(recall + specificity)/2,
                       micro_f1=rate(2*tp, 2*tp + fp + fn).item(), macro_f1=by_type.f1.mean())
            if not np.allclose([rec[k] for k in ('type_balanced_recall', 'micro_f1', 'macro_f1')],
                               [row.macro_recall, row.micro_f1, row.macro_f1], equal_nan=True):
                raise ValueError(f'Detection estimates disagree with the benchmark for {dataset}, {method}')
            records.append(rec)
    return pd.DataFrame(records), pd.concat(details, ignore_index=True)


def threshold_curves(results, blood_predictions, cns_source):
    # Keep biological truth at 5%. Only the calling threshold moves along the recall curve.
    rows = []
    for fit in results[results.role.eq('selected')].itertuples():
        if fit.benchmark == 'blood':
            truth, estimate = blood_predictions
        else:
            atlas = fit.panel.split(' · ')[-1]
            with np.load(cns_source / (atlas + '_benchmark.npz')) as archive:
                truth, estimate = archive['evaluation_truth'], archive['evaluation_' + fit.method]
        if truth.shape != estimate.shape or truth.shape != (fit.mixtures, fit.types):
            raise ValueError(f'Prediction dimensions disagree for {fit.label}')
        known = np.asarray(truth, dtype=float) >= POSITIVE
        estimate = np.asarray(estimate, dtype=float)
        valid = np.isfinite(estimate).all(axis=1)
        positives = int(known.sum())
        for threshold in CALL_CUTOFFS:
            called = (estimate >= threshold/100) & valid[:, None]
            detected = int((known & called).sum())
            if threshold == 5 and (detected, positives) != (fit.true_positive, fit.true_positive + fit.false_negative):
                raise ValueError(f'The 5% point does not recover the confusion matrix for {fit.label}')
            rows.append(dict(key=fit.key, method=fit.method, known_cutoff_pct=100*POSITIVE,
                             call_cutoff_pct=threshold, known_positives=positives,
                             true_positive=detected, recall=rate(detected, positives).item()))
    return pd.DataFrame(rows)


def note(fig, x, y, s, size=8.1, *, align='left', gid=None, **kw):
    artist = fig.text(x, y, s, va=kw.pop('va','center'), ha=align, fontsize=size, **kw)
    artist.set_gid(gid)
    return artist


def letter(fig, key, x, y):
    note(fig, x, y, key, 14.5, weight='bold', gid='panel-'+key)
    right = {"A": .204, "B": .479, "C": .479, "D": .81}[key]
    fig.add_artist(plt.Line2D([x, right], [y-.031]*2, transform=fig.transFigure,
                             color="#687d85", lw=.72))


def brace(fig, x0, x1, y, h=.008):
    mid = (x0+x1)/2
    side = .045*(x1-x0)
    points = [(x0,y-h), (x0,y), (x0+side,y), (mid-side,y), (mid,y), (mid,y+h),
              (mid,y), (mid+side,y), (x1-side,y), (x1,y), (x1,y-h)]
    codes = [MplPath.MOVETO, MplPath.CURVE3, MplPath.CURVE3, MplPath.LINETO, MplPath.CURVE3,
             MplPath.CURVE3, MplPath.CURVE3, MplPath.CURVE3, MplPath.LINETO, MplPath.CURVE3, MplPath.CURVE3]
    fig.add_artist(PathPatch(MplPath(points, codes), transform=fig.transFigure, fill=False, ec=INK, lw=.58))


def boxed(fig, bounds):
    ax = fig.add_axes(bounds)
    for edge in ax.spines.values():
        edge.set_linewidth(.8)
        edge.set_color(INK)
    ax.tick_params(length=2.7, width=.65, labelsize=7.7, pad=2)
    return ax


def heat_cell(ax, col, row, value, gid):
    fill = CMAP(value) if np.isfinite(value) else '#e8ebec'
    patch = Rectangle((col, row), 1, 1, facecolor=fill, edgecolor='white', linewidth=.5)
    patch.set_gid(gid)
    ax.add_patch(patch)
    rgb = np.array(colors.to_rgb(fill))
    linear = np.where(rgb <= .04045, rgb/12.92, ((rgb+.055)/1.055)**2.4)
    return '#ffffff' if linear @ [.2126,.7152,.0722] < .18 else '#101a22'


def plot_curves(fig, curves):
    letter(fig,'A',.009,.960)
    note(fig,.040,.960,'Pooled recall',10.5,weight='bold',style='normal')
    ax = boxed(fig,[.054,.615,.150,.284])
    ax.set_gid('axes-recall')
    ax.spines[['right','top']].set_visible(False)
    ax.axvline(5, color='#8c9294', ls=(0,(2,2)), lw=.85, zorder=0)
    for key, data in curves.groupby('key', sort=False):
        ax.plot(data.call_cutoff_pct, 100*data.recall, color=COLOURS[key], lw=1.5, marker=SHAPES[key],
                ms=3.1, markeredgewidth=0, label=NAMES[key])[0].set_gid('curve-'+key)
    ax.set(xlim=(.4,20.6), ylim=(0,103), xticks=[1,5,10,15,20], yticks=[0,25,50,75,100])
    ax.set_ylabel('Recall (%)', fontsize=8.4, fontweight='bold', fontstyle='normal', labelpad=2)
    ax.set_xlabel('Call cutoff (%)', fontsize=8.4, fontweight='bold', fontstyle='normal', labelpad=2)
    ax.legend(loc='lower left', fontsize=7.2, frameon=False, handlelength=1.25, handletextpad=.4,
              labelspacing=.14, borderaxespad=.28)


def plot_type_scores(fig, details):
    letter(fig,'B',.220,.960)
    selected = details[details.role.eq('selected')]
    for i, (field, title) in enumerate([('precision','Precision'), ('specificity','Specificity')]):
        x, width = .260 + i*.115, .104
        note(fig,x+width/2,.960,title,10.5,align='center',weight='bold',style='normal')
        ax = boxed(fig,[x,.615,width,.284])
        ax.set_gid('axes-type-'+field)
        ax.spines[['right','top']].set_visible(False)
        for j, (key, name) in enumerate(NAMES.items()):
            series = selected[selected.benchmark.eq(key)][field].dropna().sort_values()
            if series.empty:
                continue
            vals = 100*series.to_numpy()
            colour = COLOURS[key]
            b = ax.boxplot(vals, positions=[j], widths=.54, manage_ticks=False, patch_artist=True, showfliers=False,
                           boxprops=dict(edgecolor=colour,facecolor=colors.to_rgba(colour,.48),linewidth=.8),
                           whiskerprops=dict(color=INK,linewidth=.7), capprops=dict(color=INK,linewidth=.7),
                           medianprops=dict(color=INK,linewidth=1.15))
            b['boxes'][0].set_gid(f'box-{key}-{field}')
            # A deterministic horizontal offset reveals overlapping values without shifting their scores.
            offsets = ((np.arange(len(vals))*.61803398875) % 1 - .5)*.34
            ax.scatter(j+offsets, vals, s=4.2, c=colour, alpha=.82, linewidths=0, zorder=3,
                       clip_on=False).set_gid(f'points-{key}-{field}')
        ax.set(xlim=(-.56,2.56), ylim=(-2,103), xticks=range(3), xticklabels=NAMES.values(), yticks=[0,50,100])
        ax.tick_params(axis='x',labelsize=7.05)
        if i == 0:
            ax.set_ylabel('Cell-type score (%)',fontsize=8.25,fontweight='bold',fontstyle='normal',labelpad=1.6)
        else:
            ax.tick_params(axis='y',labelleft=False)
    note(fig,.369,.540,'Cell types at the 5% cutoff',8.2,align='center',weight='bold',style='normal')


def confusion_matrices(fig, results):
    letter(fig,'C',.009,.465)
    note(fig,.040,.465,'Confusion matrices at 5%',10.5,weight='bold',style='normal')
    for i, fit in enumerate(results[results.role.isin(['selected','challenger'])].itertuples()):
        x, width = .058 + i*.109, .098
        note(fig,x+width/2,.402,f'{ACRONYMS[fit.method] if fit.benchmark == "blood" else NAMES[fit.benchmark]} ({fit.mixtures:,})',7.6,align='center',weight='bold')
        ax = boxed(fig,[x,.202,width,.171])
        ax.set(xlim=(0,2),ylim=(2,0),xticks=[.5,1.5],xticklabels=['Present','Absent'],
               yticks=[.5,1.5],yticklabels=['Present','Absent'] if i==0 else [])
        ax.tick_params(length=0,pad=2,labelsize=7.15)
        if i==0:
            ax.set_ylabel('Known',fontsize=8.0,style='normal',weight='bold',labelpad=1.5)
        for j, field in enumerate(COUNTS):
            r, c = divmod(j,2)
            count = getattr(fit, field)
            total = (fit.true_positive + fit.false_negative) if r == 0 else (fit.false_positive + fit.true_negative)
            pct = rate(count,total).item()
            ink = heat_cell(ax,c,r,pct,f'confusion-tile-{fit.key}-{field}')
            ax.text(c+.5,r+.38,f'{count:,}',ha='center',va='center',color=ink,
                    fontsize=8.35,fontweight='bold').set_gid(f'count-{fit.key}-{field}')
            ax.text(c+.5,r+.76,format_pct(pct, sign=True),ha='center',va='center',
                    color=ink,fontsize=6.3).set_gid(f'row-rate-{fit.key}-{field}')
        if i==1:
            ax.set_xlabel('Called cell type',fontsize=7.9,weight='bold',fontstyle='normal',labelpad=1.4)


def format_pct(v, sign=False):
    return (f'{100*v:.1f}' + ('%' if sign else '')) if np.isfinite(v) else '—'


def distribution(ax, values, pos, colour, gid, *, horizontal=False):
    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals)]
    if not len(vals):
        return
    if len(vals)>1 and np.ptp(vals)>1e-9:
        body, = ax.violinplot(vals,positions=[pos],widths=.80,orientation='horizontal' if horizontal else 'vertical',
                              side='low' if horizontal else 'both',showextrema=False,points=64)['bodies']
        body.set(facecolor=colour, edgecolor='none', alpha=.86, gid=gid+'-shape')
    median = np.median(vals)
    if horizontal:
        median_line, = ax.plot([median,median],[pos-.31,pos],color=INK,lw=1.0,solid_capstyle='butt')
        points = ax.scatter(vals,np.full(len(vals),pos+.12),s=5,c=GRAY,lw=0)
    else:
        median_line, = ax.plot([pos-.25,pos+.25],[median,median],color=INK,lw=1.0,solid_capstyle='butt')
        points = ax.scatter(np.full(len(vals),pos),vals,s=3.5,c=INK,lw=0,alpha=.55)
    median_line.set_gid(gid+'-median')
    points.set_gid(gid+'-points')


def score_heatmap(fig, results, details):
    letter(fig,'D',.496,.960)
    note(fig,.527,.960,'Detection scores at 5%',10.5,weight='bold',style='normal')
    x, y, w, h = .620, .283, .259, .481
    rows, cols = len(MEASURES), len(results)
    ax = boxed(fig,[x,y,w,h])
    ax.set(xlim=(0,cols),ylim=(rows,0),xticks=[],yticks=np.arange(rows)+.5,
           yticklabels=[label for _,label in MEASURES])
    ax.tick_params(axis='y',length=0,pad=4,labelsize=8.15)
    for j, fit in enumerate(results.itertuples()):
        center = x + w*(j+.5)/cols
        note(fig,center,.772,ACRONYMS[fit.method],7.65,align='left',rotation=39,rotation_mode='anchor',
             va='bottom',weight='bold' if fit.role=='selected' else 'normal',gid='fit-'+fit.key)
        for i, (field, _) in enumerate(MEASURES):
            value = getattr(fit,field)
            ink = heat_cell(ax,j,i,value,f'score-tile-{fit.key}-{field}')
            ax.text(j+.5,i+.5,format_pct(value),fontsize=7.55,ha='center',va='center',color=ink,
                    fontweight='bold' if fit.role=='selected' else 'normal').set_gid(f'metric-{fit.key}-{field}')
    offset = 0
    for key in NAMES:
        count = int(results.benchmark.eq(key).sum())
        left, right = x+w*offset/cols, x+w*(offset+count)/cols
        offset += count
        brace(fig,left+.002,right-.002,.870)
        note(fig,(left+right)/2,.903,NAMES[key],8.9,align='center',weight='bold',style='normal')
    for j in results.groupby('benchmark',sort=False).size().cumsum().iloc[:-1]:
        ax.axvline(j,color='white',lw=1.55)
    bar = fig.add_axes([.907,.886,.079,.021])
    bar.pcolormesh(np.linspace(0,1,65),[0,1],np.linspace(0,1,64)[None,:],cmap=CMAP,vmin=0,vmax=1,
                   edgecolors='face',linewidth=.25,antialiased=False)
    bar.set(yticks=[],xticks=[0,.5,1],xticklabels=['0','50','100'])
    bar.tick_params(length=2,labelsize=6.8,pad=1)
    for edge in bar.spines.values():
        edge.set_visible(False)
    note(fig,.948,.943,'Percent',8,align='center',weight='bold',style='normal')
    side = boxed(fig,[.897,y,.095,h])
    side.set_gid('axes-across-fits')
    all_values = results[[f for f,_ in MEASURES]].to_numpy()
    low = max(0, min(80,10*int(np.floor((100*np.nanmin(all_values)-3)/10))))
    middle = (100+low)/2
    side.set(xlim=(low-2,102),ylim=(rows,0),xticks=[low,middle,100],yticks=[])
    side.tick_params(labelsize=7)
    for i,(field,_) in enumerate(MEASURES):
        distribution(side,100*results[field],i+.5,'#b1baba','marginal-'+field,horizontal=True)
    side.set_xlabel('Across fits (%)',fontsize=7.7,fontweight='bold',fontstyle='normal',labelpad=1.6)
    bottom = boxed(fig,[x,.081,w,.161])
    bottom.set_gid('axes-cell-f1')
    bottom.set(xlim=(0,cols),ylim=(-3,103),xticks=[],yticks=[0,50,100])
    bottom.tick_params(labelsize=6.9,pad=1.5)
    bottom.set_ylabel('Cell-type\nF1 (%)',fontsize=7.8,weight='bold',fontstyle='normal',labelpad=3)
    for j,fit in enumerate(results.itertuples()):
        vals = details.loc[details.key.eq(fit.key),'f1'].dropna().to_numpy()
        colour = '#176d86' if fit.role=='selected' else '#b45030'
        distribution(bottom,100*vals,j+.5,colour,'cell-f1-'+fit.key)
    for x0,title,colour in [(x+.017,'Figure 4 method','#176d86'),(x+.149,'Comparator','#b45030')]:
        fig.add_artist(Rectangle((x0,.027),.011,.014,transform=fig.transFigure,facecolor=colour,edgecolor='none'))
        note(fig,x0+.015,.034,title,7.7,weight='bold' if title.startswith('Figure') else 'normal')


def render(out, results, details, curves, dpi):
    (out/'legends').mkdir(parents=True,exist_ok=True)
    (out/'source_data').mkdir(exist_ok=True)
    table = out/'Supplementary_Table_Figure_S4.csv'
    by_type = out/'source_data/cell_type_detection.tsv'
    by_cutoff = out/'source_data/recall_by_cutoff.tsv'
    results.to_csv(table,index=False,float_format='%.12g')
    details.to_csv(by_type,sep='\t',index=False,float_format='%.12g')
    curves.to_csv(by_cutoff,sep='\t',index=False,float_format='%.12g')
    with plt.rc_context({'font.family':'Liberation Sans','font.size':8,'text.color':INK,
                         'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,
                         'axes.edgecolor':INK,'svg.fonttype':'none','pdf.fonttype':42}):
        fig = plt.figure(figsize=SIZE,facecolor='white')
        plot_curves(fig,curves)
        plot_type_scores(fig,details)
        confusion_matrices(fig,results)
        score_heatmap(fig,results,details)
        files = export_figure(fig,out/'Supplementary_Figure_4',dpi)

    selected = results[results.role.eq('selected')].set_index('key')
    b,t,z = (selected.loc[k] for k in NAMES)
    names = {**SHORT, 'encoder_BRM_consensus': 'an equal average of the supervised encoder–decoder and Bayesian read-mixture fraction estimates'}
    method_key = ' '.join(f'{ACRONYMS[m]} denotes {names[m]}.' for m in dict.fromkeys(results.method))
    captions = [
        'Supplementary Figure 4. Detecting cell types in mixtures of known composition.',
        f'Panels A and B use the selected methods. Panel C compares the encoder–decoder (ED) with its equal-weight average with the Bayesian read mixture (EB50) on identical mixtures. Blood uses {ACRONYMS[b.method]} on {b.mixtures:,} mixtures from previously unseen GSE184269 donors. Tian and Zhou use {ACRONYMS[t.method]} on {t.mixtures:,} and {z.mixtures:,} independently seeded within-atlas mixtures generated under observed sequencing coverage. Their atlas panels contain {int(t.types)} and {int(z.types)} CNS types. These benchmarks measure recovery of constructed mixtures. Clinical cell fractions were unavailable.',
        'A. Each curve plots pooled recall as the estimated fraction required to call a type present increases from 1% to 20%. The known-positive definition stays fixed at a true fraction of at least 5%. The vertical dashed line marks the 5% decision used in B–D. A mixture with an unavailable estimate contributes no positive calls. Differences between curves also reflect the donors, atlas and coverage of each benchmark.',
        'B. Each point is one cell type with a defined score at the 5% cutoff. Precision is TP/(TP + FP), the fraction of positive calls that were correct. Specificity is TN/(TN + FP), the fraction of known negatives correctly excluded. Boxes span the 25th to 75th percentiles. The line marks the median and whiskers extend to the most extreme observations within 1.5 interquartile ranges. All finite values are plotted, including true zeroes. A cell type absent from the known mixtures has zero precision if the method calls it present at least once. An undefined ratio is omitted.',
        'C. Several cell types can be present in one mixture. Each mixture contributes one decision per cell type. Rows are known presence or absence and columns are called presence or absence. The upper row gives true positives (TP) and missed detections (FN). The lower row gives false positives (FP) and true negatives (TN). Each tile shows its observed count and percentage of that row. Both known and called presence use the 5% cutoff. For example, B, T and NK fractions of 50%, 30% and 20% estimated as 40%, 45% and 15% have absolute errors of 10, 15 and 5 percentage points (pp). Halving their sum counts each transfer once and gives a 15 pp mixture error.',
        f'D. Methods are compared on identical mixtures within each benchmark. Bold column labels and values identify the Figure 4 methods. NNLS stands for non-negative least squares. SM-NNLS uses stable markers. O-NNLS is the original method shown by black dots in Figure 4C. The two CNS columns in each pair compare a sum-to-one quadratic fit (QP) and a normalized nonnegative least-squares fit. Both use the same depth weights. {method_key}',
        f'Tile values are percentages. Precision, recall, specificity and pooled F1 pool all mixture–type decisions. Recall is TP/(TP + FN). Type-balanced recall (macro recall) gives equal weight to each cell type with at least one known positive. Binary balanced accuracy gives equal weight to the two detection outcomes and equals (pooled recall + pooled specificity)/2. Pooled F1 is 2TP/(2TP + FP + FN). Macro F1 averages the individual cell-type F1 scores over types with a known positive. Eligible types for type-balanced recall and macro F1 numbered {int(b.positive_types)} of {int(b.types)} for blood, {int(t.positive_types)} of {int(t.types)} for Tian and {int(z.positive_types)} of {int(z.types)} for Zhou. Types absent from the truth still contribute false positives and true negatives to the pooled counts.',
        'The right-hand distributions show all benchmark–method values in each metric row. The distributions below the heatmap show individual cell-type F1 scores within each column. Points mark the observed values and black ticks mark medians. Shapes describe variation across the plotted values. The same light mint to deep indigo scale encodes percentages in C and D.',
        'The panel arrangement follows Figure 2 of Azodi et al., G3 (2019), doi 10.1534/g3.119.400498. All plots were redrawn for these methylation benchmarks. ' + STYLE_REFERENCE,
    ]
    cap = out/'legends/Supplementary_Figure_4_caption.txt'
    if note := reference_refit.caption():
        captions.append(note)
    cap.write_text('\n\n'.join(captions)+'\n')
    return [*files,by_type,by_cutoff,table,cap]
