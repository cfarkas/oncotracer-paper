"""Matched developmental comparisons and conservative Figure 4 promotion gates."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from retraining_common import ROOT, module, now, stamp, verify, write_json

KEY = ['task', 'fold', 'coverage_sample', 'replicate']
SEED = ROOT / 'blood_menet/fine_reference_expansion_20261125'


def selected_tables(folder):
    folder = Path(folder)
    complete = json.loads((folder / 'completed_fine.json').read_text())
    policy = json.loads((folder / 'provenance/policy_fine.json').read_text())
    if complete['identity'] != policy['identity']:
        raise ValueError('Completed model identity differs from training policy')
    selection = json.loads((folder / 'provenance/fine_final_selection.json').read_text())
    method = selection['selected_recipe']
    training = json.loads((folder / 'models' / ('fine_final_' + method) / 'training.json').read_text())
    verify(training['weights'])
    paths = [folder / 'source_data' / ('fine_heldout_' + x + '.tsv') for x in ['mixtures', 'cell_types']]
    tables = [pd.read_csv(p, sep='\t') for p in paths]
    return [d[d.method == method].copy() for d in tables], method, paths


def class_metrics(cell):
    rows = []
    for label, h in cell.groupby('cell_type'):
        pos = h[h.evaluable & (h.true_fraction > 0)]
        neg = h[h.evaluable & (h.true_fraction == 0)]
        mae = float((pos.predicted_fraction-pos.true_fraction).abs().mean()) if len(pos) else None
        fpr = float((neg.predicted_fraction > .05).mean()) if len(neg) else None
        rows.append(dict(cell_type=label, positive_MAE=mae, false_positive_rate=fpr,
                         positive_attempts=len(pos), positive_folds=pos.fold.nunique(),
                         supported=bool(len(pos) >= 30 and pos.fold.nunique() >= 2
                                        and mae is not None and mae <= .1
                                        and fpr is not None and fpr <= .1)))
    return rows


def compare(candidate, candidate_cells, incumbent, incumbent_cells):
    for df in [candidate, incumbent]:
        if df.duplicated(KEY).any() or not np.isfinite(df.total_variation).all():
            raise ValueError('Duplicated or nonfinite evaluation')
        if not df.total_variation.between(0, 1).all():
            raise ValueError('Mixture error outside [0,1]')
    a = candidate.sort_values(KEY).reset_index(drop=True)
    b = incumbent.sort_values(KEY).reset_index(drop=True)
    if not a[KEY].equals(b[KEY]):
        raise ValueError('Candidate and incumbent evaluation cases differ')
    ck = KEY + ['cell_type']
    ca = candidate_cells.sort_values(ck).reset_index(drop=True)
    cb = incumbent_cells.sort_values(ck).reset_index(drop=True)
    if ca.duplicated(ck).any() or cb.duplicated(ck).any() or not ca[ck].equals(cb[ck]):
        raise ValueError('Subtype evaluation cases differ')
    if not np.array_equal(ca.true_fraction, cb.true_fraction):
        raise ValueError('Candidate and incumbent truth differs')
    for mixtures, cells in [(a, ca), (b, cb)]:
        sums = cells.groupby(KEY).predicted_fraction.sum()
        error = cells.assign(err=(cells.predicted_fraction-cells.true_fraction).abs()).groupby(KEY).err.sum()/2
        valid = mixtures.set_index(KEY).evaluable
        if not np.allclose(sums[valid], 1, atol=1e-5):
            raise ValueError('Predictions do not sum to one')
        if not np.allclose(error[valid], mixtures.set_index(KEY).loc[valid, 'total_variation'], atol=1e-6):
            raise ValueError('Reported errors differ from predictions')
        if not (mixtures.loc[~mixtures.evaluable, 'total_variation'] == 1).all():
            raise ValueError('Unassessed attempts must remain as maximum error')
    cc, bc = class_metrics(ca), class_metrics(cb)
    supported = {r['cell_type'] for r in cc if r['supported']}
    previous = {r['cell_type'] for r in bc if r['supported']}
    def negatives(cells):
        n = cells[cells.evaluable & (cells.true_fraction == 0)]
        return float((n.predicted_fraction > .05).mean()) if len(n) else None
    nf, bf = negatives(ca), negatives(cb)
    er = next((r['false_positive_rate'] for r in cc if r['cell_type'] == 'Erythroid progenitor'), None)
    old_er = next((r['false_positive_rate'] for r in bc if r['cell_type'] == 'Erythroid progenitor'), None)
    median, old_median = float(a.total_variation.median()), float(b.total_variation.median())
    gates = dict(
        median_error_at_most_15pp=median <= .15,
        p90_error_at_most_30pp=float(a.total_variation.quantile(.9)) <= .30,
        at_least_10percent_median_improvement=old_median > 0 and median <= .9*old_median,
        no_fold_mean_regression=bool((a.groupby('fold').total_variation.mean() <= b.groupby('fold').total_variation.mean()+1e-12).all()),
        all_attempts_assessable=bool(a.evaluable.all()),
        more_supported_subtypes=len(supported) > len(previous),
        preserves_supported_subtypes=previous <= supported,
        no_increase_in_false_detections=nf is not None and bf is not None and nf <= bf+1e-12,
        no_increase_in_false_erythroid=er is not None and old_er is not None and er <= old_er+1e-12)
    return dict(eligible=all(gates.values()), gates=gates, supported_states=sorted(supported),
                previous_supported_states=sorted(previous), candidate_median_TV_pp=100*median,
                incumbent_median_TV_pp=100*old_median, false_positive_rate=nf,
                incumbent_false_positive_rate=bf, erythroid_false_positive_rate=er,
                incumbent_erythroid_false_positive_rate=old_er, class_metrics=cc,
                evaluation_attempts=len(a), evaluation_scope='Previously examined development folds; not clinical validation')


def promotion_decision(folder, incumbent=None):
    folder = Path(folder).resolve()
    active = ROOT / 'provenance/active_blood_model.json'
    if incumbent is None and active.exists():
        current = json.loads(active.read_text())
        if Path(current['experiment']).resolve() == folder:
            verify(current['decision'])
            return json.loads(Path(current['decision']['path']).read_text())
    if incumbent is None:
        incumbent = Path(json.loads(active.read_text())['experiment']) if active.exists() else SEED
    incumbent = Path(incumbent).resolve()
    (a, ca), method, paths = selected_tables(folder)
    (b, cb), old_method, old_paths = selected_tables(incumbent)
    result = compare(a, ca, b, cb)
    policies = [json.loads((p/'provenance/policy_fine.json').read_text()) for p in [folder, incumbent]]
    identities = []
    for policy in policies:
        deps = policy['config']['dependencies']
        patient = next(x for x in deps if Path(x['path']).name == 'patients.npz')
        verify(patient);identities.append(patient['sha256'])
    if identities[0] != identities[1]:
        raise ValueError('Candidate and incumbent patient inputs differ')
    result['gates']['complete_frozen_development_benchmark'] = len(a) == 1728 and set(a.fold) == {0,1,2}
    with np.load(folder/'inputs/references.npz',allow_pickle=False) as ar, np.load(incumbent/'inputs/references.npz',allow_pickle=False) as br:
        ai=set(ar['id'][np.isin(ar['role'],['train','auxiliary_fine_reference'])])
        bi=set(br['id'][np.isin(br['role'],['train','auxiliary_fine_reference'])])
        result['gates']['retains_incumbent_fitting_profiles'] = bi <= ai
    projection = pd.read_csv(folder / 'source_data/fine_patient_projections.tsv', sep='\t')
    groups = projection.groupby('sample')
    result['gates']['all_12_patient_projections_assessable'] = bool(
        len(groups) == 12 and len(projection) == 12*17 and not projection.duplicated(['sample','cell_type']).any()
        and projection.assessable.all() and np.isfinite(projection.fraction).all()
        and projection.fraction.between(0,1).all()
        and np.allclose(groups.fraction.sum(), 1, atol=1e-5))
    result['eligible'] = all(result['gates'].values())
    result.update(assessed_at=now(), experiment=str(folder), incumbent=str(incumbent),
                  method=method, incumbent_method=old_method, clinical_accuracy_validated=False,
                  training_selection='Inner validation only; outer data used only for this development promotion decision',
                  inputs=[stamp(p) for p in paths+old_paths+[folder/'provenance/fine_final_selection.json',
                          incumbent/'provenance/fine_final_selection.json',folder/'source_data/fine_patient_projections.tsv',
                          folder/'completed_fine.json',folder/'provenance/policy_fine.json',
                          folder/'models/fine_final_references.npz',folder/'models'/('fine_final_'+method)/'weights.pt']])
    write_json(folder/'promotion_decision.json', result)
    return result


def report(folder, device='cpu'):
    """Use the frozen arithmetic routines; produce a report for all new recipes."""
    from types import SimpleNamespace
    folder = Path(folder)
    api = module('45_assess_fine_reference_expansion.py', 'incremental_report_api')
    df, cell, summary, pairs, support = api.read_comparison(folder)
    for name, table in [('all_matched_mixtures',df),('method_comparison',summary),('fold_comparison',pairs),('class_support',support)]:
        table.to_csv(folder/'source_data'/f'{name}.csv', index=False)
    epochs = pd.concat([pd.read_csv(p, sep='\t') for p in sorted((folder/'models').glob('*/epochs.tsv'))], ignore_index=True)
    epochs.to_csv(folder/'source_data/training_epochs.csv', index=False)
    donors, donor_summary = api.assess_new_donors(folder, SimpleNamespace(device=device,batch_size=64))
    api.coverage_diagnostics(folder, cell)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    selected = json.loads((folder/'provenance/fine_final_selection.json').read_text())['selected_recipe']
    confusion = []
    with PdfPages(folder/'figures/Training_comparison.pdf') as pdf:
        fig, ax = plt.subplots(figsize=(11,5), layout='constrained')
        ordered = summary.sort_values('median_TV_pp')
        ax.barh(ordered.method, ordered.median_TV_pp, color='#2876A8')
        ax.set_xlabel('Median mixture error (percentage points; all 1,728 attempts)')
        ax.set_title('Blood/marrow fine-state development comparison', weight='bold');pdf.savefig(fig);plt.close(fig)
        recipes = sorted(epochs.recipe.unique())
        fig, axes = plt.subplots(1,len(recipes),figsize=(6*len(recipes),5),squeeze=False,layout='constrained')
        for ax, recipe in zip(axes[0],recipes):
            for name,g in epochs[(epochs.recipe==recipe)&epochs.model.str.endswith('_inner')].groupby('model'):
                ax.plot(g.epoch,100*g.validation_mean_TV,label=name.split('_fold')[1].split('_')[0],lw=2)
            ax.set_title(recipe);ax.set_xlabel('Epoch');ax.set_ylabel('Inner-validation mean error (pp)');ax.legend(title='Fold')
        pdf.savefig(fig);plt.close(fig)
        for method in ['neural_weighting_NNLS',selected]:
            classes=sorted(cell.cell_type.unique());matrix=np.zeros((len(classes),len(classes)+1),int)
            for _,g in cell[cell.method==method].groupby(KEY):
                g=g.set_index('cell_type').reindex(classes)
                if g.true_fraction.max()<.99999:continue
                i=int(g.true_fraction.to_numpy().argmax());j=int(g.predicted_fraction.to_numpy().argmax()) if g.evaluable.all() else len(classes)
                matrix[i,j]+=1
            for i,c in enumerate(classes):
                for j,p in enumerate(classes+['Unassessed']):confusion.append(dict(method=method,true_label=c,predicted_label=p,count=int(matrix[i,j])))
            denominator=matrix.sum(1,keepdims=True)
            percent=np.divide(100*matrix,denominator,out=np.zeros_like(matrix,dtype=float),where=denominator>0)
            fig,ax=plt.subplots(figsize=(13,10),layout='constrained');im=ax.imshow(percent,vmin=0,vmax=100,cmap='Blues',aspect='auto')
            ax.set_xticks(range(len(classes)+1),classes+['Unassessed'],rotation=65,ha='right');ax.set_yticks(range(len(classes)),classes)
            ax.set_title(method+' — pure simulated states');fig.colorbar(im,ax=ax,label='Row percentage');pdf.savefig(fig);plt.close(fig)
    pd.DataFrame(confusion).to_csv(folder/'source_data/confusion_matrices.csv',index=False)
    note = ('Previously examined study/donor development folds and repeated within-study donor checks. '
            'No clinical cell fractions, malignant fractions or additional CpG calls are established.\n')
    (folder/'assessment_summary.txt').write_text(note+'\n'+summary.to_string(index=False)+'\n\n'+donor_summary.to_string(index=False)+'\n')
    write_json(folder/'report_complete.json',dict(completed_at=now(),outputs=[stamp(folder/'figures/Training_comparison.pdf'),
               stamp(folder/'source_data/class_support.csv'),stamp(folder/'source_data/confusion_matrices.csv')]))
