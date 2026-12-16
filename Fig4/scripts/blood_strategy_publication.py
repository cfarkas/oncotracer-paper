"""Figure 4C adoption of the strategy selected by the frozen blood/marrow strategy benchmark.

The benchmark (Fig4/blood_strategies, Supplementary Figure 3) compares seven candidates with two NNLS
comparators under a decision rule written before any outer-fold prediction existed.  This module never
re-decides: it verifies the frozen rule and code hashes, recomputes the decision from the saved summary
and requires the saved and recomputed decisions to agree before anything is displayed.

  freeze   copy the Figure 4C values currently displayed (previous NNLS) into the run with hashes;
           these values stay on the figure as black comparison points.
  publish  rebuild Figure 4 with the adopted strategy's final-partition clinical projections as bars, in the
           order of make_figure4.sh: Figure 4 05_prepare_blood_update and 06_render, Supplementary Figure 3
           06_render and 07_validate (its caption states what Figure 4C displays), then Figure 4 07_validate
           and 08_record_paper_update; any failure restores every Figure 4 and Supplementary Figure 3 output
           from the transaction backup.
  restore  return both figures to the files saved by the most recent publish transaction.
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from common import ROOT, PAPER, now, load_json, read_tsv, write_tsv, write_json, stamp, sha

KIND = 'blood_strategy_benchmark_v1'
RUN = ROOT / 'blood_strategies' / 'run_20261128'
BENCH = ROOT / 'blood_strategies' / 'scripts'
SUPPLEMENT = PAPER / 'Supp3' / 'Supplementary_Figure_3.pdf'
SUPPLEMENT_FILES = ['Supplementary_Figure_3.pdf', 'Supplementary_Figure_3.svg', 'Supplementary_Figure_3.png',
                    'Supplementary_Table_Figure_S3.csv', 'legends/Supplementary_Figure_3_caption.txt', 'index.html',
                    'provenance/rendering.json', 'provenance/validation.json']
# Supplementary Figure 3 records which strategy Figure 4C displays and the Figure 4 validator re-checks that record,
# so the supplement is re-rendered and fully validated between the Figure 4 render and the Figure 4 validation.
STEPS = [('Fig4', '05_prepare_blood_update.py'), ('Fig4', '06_render.py'), ('Supp3', '06_render.py'),
         ('Supp3', '07_validate.py'), ('Fig4', '07_validate.py'), ('Fig4', '08_record_paper_update.py')]
DISPLAY_FILES = ['source_data/blood_model_update/patient_projections.tsv', 'source_data/blood_model_update/nnls_per_reference_fit.tsv',
                 'source_data/blood_model_update/cell_palette.tsv', 'provenance/blood_model_display.json']
DENOMINATOR = 'Conditional allocation among 17 normal blood/marrow references'
# Figure text exists only for strategies whose method description has been written and reviewed.
METHODS = {'encoder_decoder': dict(display_method='supervised_encoder_decoder', bar_label='Encoder–decoder',
                                   parent_label='Encoder–decoder parent total')}


def bench():
    if str(BENCH) not in sys.path:
        sys.path.insert(0, str(BENCH))
    import core
    import evaluate
    return core, evaluate


def publication(run):
    return Path(run) / 'publication'


def check_stamp(item):
    if sha(item['path']) != item['sha256']:
        raise ValueError('Changed file: ' + item['path'])


def checked_decision(run=RUN):
    """Frozen rule, code and models unchanged; saved decision equals the recomputed one."""
    import pandas as pd
    core, evaluate = bench()
    run = Path(run).resolve()
    rule = load_json(run / 'provenance/decision_rule.json')
    if rule['outer_results_existed']:
        raise ValueError('Decision rule was written after outer results existed')
    for item in rule['code'] + rule['frozen_models']:
        core.verify(item)
    for key in ['primary_set', 'comparators', 'gates', 'reported_not_gating', 'tie_break']:
        if rule[key] != evaluate.DECISION_RULE[key]:
            raise ValueError('Evaluation code no longer matches the frozen rule: ' + key)
    written = np.datetime64(rule['written_at'].replace('+00:00', ''))
    for path in sorted((run / 'predictions').glob('*.npz')):
        if np.datetime64(path.stat().st_mtime_ns, 'ns') <= written:
            raise ValueError('Prediction predates the frozen rule: ' + path.name)
    decision = load_json(run / 'provenance/decision.json')
    for item in decision['outputs']:
        check_stamp(item)
    summary = pd.read_csv(run / 'source_data/strategy_summary.tsv', sep='\t')
    clinical = pd.read_csv(run / 'source_data/clinical_projections.tsv', sep='\t')
    assessable = {m: bool(g.assessable.all()) and g['sample'].nunique() == 12 for m, g in clinical.groupby('method')}
    if assessable != decision['clinical_assessable']:
        raise ValueError('Clinical assessability differs from the saved decision')
    fresh = evaluate.decide(summary, assessable, rule['candidates'])
    if fresh['adopted'] != decision['adopted'] or [(c['method'], c['gates']) for c in fresh['candidates']] != \
            [(c['method'], c['gates']) for c in decision['candidates']]:
        raise ValueError('Saved decision differs from the decision recomputed with the frozen rule')
    if not decision['adopted']:
        raise ValueError('No strategy passed the frozen rule; Figure 4C is retained')
    if decision['adopted'] not in METHODS:
        raise ValueError('No reviewed Figure 4 description exists for ' + decision['adopted'])
    return rule, decision, summary, clinical


def frozen_incumbent(run=RUN):
    record = load_json(publication(run) / 'incumbent.json')
    for item in record['copies']:
        check_stamp(item)
    folder = publication(run) / 'incumbent'
    rows = {(r['sample'], r['cell_type']): r for r in read_tsv(folder / 'patient_projections.tsv')}
    return record, rows, read_tsv(folder / 'cell_palette.tsv')


def freeze(run=RUN, root=ROOT):
    sys.path.insert(0, str(root / 'blood_menet/scripts'))
    from autoencoder_nnls_training import display_identity
    run = Path(run).resolve()
    folder = publication(run) / 'incumbent'
    identity = display_identity(root)
    if (publication(run) / 'incumbent.json').exists():
        record, _, _ = frozen_incumbent(run)
        if record['display_identity'] != identity:
            raise ValueError('A different Figure 4C was frozen earlier; inspect ' + str(publication(run)))
        print('Current Figure 4C already frozen in', folder)
        return record
    active = root / 'provenance/active_blood_model.json'
    display = load_json(root / 'provenance/blood_model_display.json')
    if display.get('kind') == KIND:
        raise ValueError('Figure 4C already shows a strategy-benchmark display; nothing to freeze')
    folder.mkdir(parents=True)
    copies = []
    for name in DISPLAY_FILES:
        shutil.copy2(root / name, folder / Path(name).name)
        copies.append(dict(stamp(folder / Path(name).name), copied_from=str(root / name), source_sha256=sha(root / name)))
    record = dict(created_at=now(), script=stamp(__file__), display_identity=identity, copies=copies,
                  previous_display=dict(kind=display.get('kind'), status=display['status'], display_method=display['display_method'],
                                        experiment=display['experiment'], reference_fits=display.get('reference_fits')),
                  previous_active_selection=load_json(active) if active.exists() else None,
                  figure=stamp(root / 'Figure_4.pdf'),
                  note='Figure 4C values displayed before the strategy benchmark adoption; shown afterwards as black comparison points.')
    write_json(publication(run) / 'incumbent.json', record)
    print('Froze the current Figure 4C display in', folder)
    return record


def figure_numbers(run, decision, summary, clinical, previous):
    """Every number quoted in the Figure 4 caption, recomputed from the run's source tables."""
    import pandas as pd
    adopted = decision['adopted']
    s = summary.set_index(['method', 'regime', 'partition'])

    def value(method, partition, column='mean_TV_pp', regime='read'):
        return float(s.loc[(method, regime, partition), column])

    post = pd.read_csv(run / 'source_data/posthoc_paired_bootstrap.tsv', sep='\t')
    pre = pd.read_csv(run / 'source_data/paired_bootstrap.tsv', sep='\t')

    def paired(table, comparator, scope=None):
        t = table[(table.method == adopted) & (table.comparator == comparator) & (table.regime == 'read')]
        if scope is not None:
            t = t[t.scope == scope]
        if len(t) != 1:
            raise ValueError(f'Expected one paired comparison for {adopted} vs {comparator} {scope}')
        r = t.iloc[0]
        return dict(difference=float(r.mean_difference_pp), low=float(r.ci95_low_pp), high=float(r.ci95_high_pp))

    shown = ['NNLS_incumbent', 'NNLS_same_pool', 'NNLS_reproducible', adopted]
    common_cases = {m: int(s.loc[(m, 'read', 'outer_pooled'), 'common_cases']) for m in shown}
    if len(set(common_cases.values())) != 1:
        raise ValueError('Methods were compared on different common-case sets')
    mine = clinical[clinical.method == adopted].pivot(index='sample', columns='cell_type', values='fraction')
    change = {sid: 50 * sum(abs(float(mine.loc[sid, c]) - float(previous[sid, c]['nnls_fraction'])) for c in mine.columns)
              for sid in mine.index}
    numbers = dict(
        attempts=int(s.loc[(adopted, 'read', 'outer_pooled'), 'attempts']),
        candidates=len(decision['candidates']), passing=sum(c['surpasses_NNLS'] for c in decision['candidates']),
        mean={m: value(m, 'outer_pooled') for m in ['NNLS_incumbent', 'NNLS_same_pool', 'NNLS_reproducible', adopted]},
        median={m: value(m, 'outer_pooled', 'median_TV_pp') for m in ['NNLS_incumbent', 'NNLS_same_pool', 'NNLS_reproducible', adopted]},
        folds={f: value(adopted, f) for f in ['outer_fold1', 'outer_fold2', 'outer_fold3']},
        independent={m: value(m, 'GSE35069_independent_study') for m in ['NNLS_incumbent', 'NNLS_same_pool', 'NNLS_reproducible', adopted]},
        unseen={m: value(m, 'GSE184269_unseen_donors') for m in ['NNLS_incumbent', 'NNLS_same_pool', 'NNLS_reproducible', adopted]},
        macro_FPR={m: value(m, 'outer_pooled', 'macro_FPR_pct') for m in ['NNLS_incumbent', 'NNLS_same_pool', adopted]},
        incumbent_unassessable=int(s.loc[('NNLS_incumbent', 'read', 'outer_pooled'), 'attempts']
                                   - s.loc[('NNLS_incumbent', 'read', 'outer_pooled'), 'assessable']),
        common_cases=common_cases[adopted], common_mean={m: value(m, 'outer_pooled', 'common_mean_TV_pp') for m in shown},
        versus_same_pool=paired(pre, 'NNLS_same_pool'), versus_incumbent=paired(pre, 'NNLS_incumbent'),
        versus_reproducible=paired(post, 'NNLS_reproducible', 'outer_pooled'),
        versus_reproducible_fold3=paired(post, 'NNLS_reproducible', 'outer_fold3'),
        versus_reproducible_unseen=paired(post, 'NNLS_reproducible', 'GSE184269_unseen_donors'),
        change_from_previous_TV_pp=dict(sorted(change.items())),
        libraries_all_states_above_1pct=int(((mine > 0.01).sum(1) == mine.shape[1]).sum()))
    return numbers


def fitting_pool(core):
    with np.load(core.REFERENCES, allow_pickle=False) as z:
        ref = {k: z[k] for k in ['fine', 'study', 'role', 'group']}
    usable = core.eligible(ref)
    return int(usable.sum()), sorted(set(ref['study'][usable].tolist())), int(len(set(ref['group'][usable].tolist())))


def prepare_selected(selection, root=ROOT):
    core, _ = bench()
    run = Path(selection['experiment']).resolve()
    check_stamp(selection['decision'])
    rule, decision, summary, clinical = checked_decision(run)
    adopted = decision['adopted']
    meta = METHODS[adopted]
    record, previous, palette = frozen_incumbent(run)
    colors = {r['cell_type']: r for r in palette}
    rows_in = clinical[clinical.method == adopted]
    with np.load(run / 'predictions/final__clinical__measured.npz', allow_pickle=False) as z:
        classes = [str(c) for c in z['classes']]
        npz_prediction = z['pred_' + adopted]
    patient = core.load_patients()
    samples = list(patient['samples'])
    if set(classes) != set(colors) or len(classes) != 17 or len(samples) != 12 or len(rows_in) != 204:
        raise ValueError('Figure 4 requires the same 12 libraries and 17 fine states')
    if set(zip(rows_in['sample'], rows_in['cell_type'])) != set(previous):
        raise ValueError('Displayed cohort or taxonomy differs from the frozen Figure 4C')
    with np.load(run / 'models/final/encoder_decoder_panel.npz', allow_pickle=False) as z:
        ix = z['ix']
    sites = patient['sites'][:, ix]
    value = {(r.sample, r.cell_type): float(r.fraction) for r in rows_in.itertuples()}
    for i, sid in enumerate(samples):
        for k, c in enumerate(classes):
            if not np.isclose(value[sid, c], float(npz_prediction[i, k]), atol=1e-9):
                raise ValueError('Clinical projection table differs from the saved prediction archive')
    if not rows_in.assessable.all():
        raise ValueError('Unassessable clinical projection')
    rows, fits = [], []
    order = [r['cell_type'] for r in palette]
    for i, sid in enumerate(samples):
        for c in order:
            old = previous[sid, c]
            bar = value[sid, c]
            rows.append(dict(sample=sid, cell_type=c, broad_lineage=colors[c]['broad_lineage'], training_parent=core.FINE_PARENT[c],
                             nnls_fraction=bar, comparison_fraction=float(old['nnls_fraction']),
                             nnls_reference_fit_min=bar, nnls_reference_fit_max=bar,
                             comparison_fit_min=float(old['nnls_reference_fit_min']), comparison_fit_max=float(old['nnls_reference_fit_max']),
                             comparison_observed_regions_min=int(old['observed_regions_min']),
                             comparison_observed_CpGs_min=int(old['observed_CpGs_min']),
                             observed_regions_min=int((sites[i] > 0).sum()), observed_CpGs_min=int(sites[i].sum()),
                             nnls_supported=False, comparison_supported=old['nnls_supported'] == 'True', denominator=DENOMINATOR,
                             status='pre-specified benchmark adoption; clinical_cell_percentages_unvalidated', bar_method=adopted))
            fits.append(dict(sample=sid, cell_type=c, reference_seed='final_partition_model', fraction=bar, method=meta['display_method']))
    out = root / 'source_data/blood_model_update'
    out.mkdir(parents=True, exist_ok=True)
    write_tsv(out / 'patient_projections.tsv', rows)
    write_tsv(out / 'nnls_per_reference_fit.tsv', fits)
    write_tsv(out / 'cell_palette.tsv', palette)
    profiles, studies, groups = fitting_pool(core)
    model = load_json(run / 'models/final/encoder_decoder.json')
    numbers = figure_numbers(run, decision, summary, clinical, previous)
    relative = Path(run).relative_to(root).as_posix()
    write_json(root / 'provenance/blood_model_display.json', dict(
        kind=KIND, completed_at=now(), script=stamp(__file__), experiment=str(run), adopted_method=adopted,
        status='benchmark_promoted_exploratory', clinical_cell_percentages_validated=False, automatic_acceptance_overridden=False,
        trained_model_accuracy_gate_passed=True, accuracy_gate='pre-specified simulated-mixture rule (decision_rule.json); not clinical validation',
        display_method=meta['display_method'], comparison_method='previous_Figure4_NNLS', comparison_export_method='previous_Figure4_NNLS',
        comparison_label='Previous NNLS', bar_label=meta['bar_label'], parent_label=meta['parent_label'],
        comparison_reference=load_json(publication(run) / 'incumbent/blood_model_display.json').get('reference_label', 'blood_17states_7studies'),
        comparison_source=(publication(run) / 'incumbent/patient_projections.tsv').relative_to(root.parent).as_posix(),
        comparison_status='previous NNLS estimate; clinical fractions unvalidated',
        bar_range_type='single final model fit',
        comparison_range_type='previous NNLS range over its reference fits, not a confidence interval; not drawn',
        panel_c_description='Encoder-decoder bars adopted by the pre-specified strategy benchmark and previous NNLS points; conditional normal-blood allocations',
        reference_label=f'blood_17states_{len(studies)}studies', reference_fits=1, samples=12, cell_types=17,
        no_nanomix_gating=True, intervals_displayed=False,
        acceptance_decision=stamp(run / 'provenance/decision.json'), model_assessment=stamp(run / 'source_data/strategy_summary.tsv'),
        baseline_implementation=stamp(BENCH / 'core.py'), inputs=[stamp(core.REFERENCES), stamp(core.PATIENTS)],
        models=[stamp(run / 'models/final' / n) for n in ['encoder_decoder.pt', 'encoder_decoder.json', 'encoder_decoder_panel.npz']],
        evidence=[stamp(run / 'provenance/decision_rule.json'), stamp(run / 'source_data/clinical_projections.tsv'),
                  stamp(run / 'predictions/final__clinical__measured.npz'), stamp(run / 'source_data/paired_bootstrap.tsv'),
                  stamp(run / 'source_data/posthoc_paired_bootstrap.tsv'), stamp(publication(run) / 'incumbent.json'),
                  *[{k: item[k] for k in ['path', 'bytes', 'sha256']} for item in record['copies']]],
        outputs=[stamp(out / n) for n in ['patient_projections.tsv', 'nnls_per_reference_fit.tsv', 'cell_palette.tsv']],
        fitting_profiles=profiles, fitting_studies=studies, fitting_donor_groups=groups, model_regions=int(len(ix)),
        training_mixtures=int(model['training_mixtures']), best_epoch=int(model['encoder_decoder']['best_epoch']),
        attempts=numbers['attempts'], numbers=numbers,
        static_median_TV_pp=numbers['median']['NNLS_incumbent'], neural_median_TV_pp=numbers['median'][adopted],
        incumbent_median_TV_pp=numbers['median']['NNLS_incumbent'], same_pool_median_TV_pp=numbers['median']['NNLS_same_pool'],
        report_path=str(SUPPLEMENT),
        index_replacements=[
            ['<a href="blood_menet/retrained_20261123/figures/training_and_confusion_matrices.pdf">Completed training and confusion matrices</a>',
             f'<a href="{relative}/provenance/decision.json">Frozen strategy rule and decision</a>'],
            ['<a href="blood_menet/retrained_20261123/source_data/method_comparison.tsv">Current model comparison</a>',
             f'<a href="{relative}/source_data/strategy_summary.tsv">Strategy benchmark summary</a>']]))
    return True


def validate_display(display, predictions):
    run = Path(display['experiment'])
    rule, decision, summary, clinical = checked_decision(run)
    if display['adopted_method'] != decision['adopted'] or display['kind'] != KIND:
        raise ValueError('Displayed method differs from the frozen decision')
    record, previous, _ = frozen_incumbent(run)
    current = {(r.sample, r.cell_type): float(r.fraction) for r in clinical[clinical.method == decision['adopted']].itertuples()}
    if set(current) != set(predictions) or set(previous) != set(predictions):
        raise ValueError('Changed displayed cohort')
    for key, r in predictions.items():
        if not np.isclose(float(r['nnls_fraction']), current[key], atol=1e-12):
            raise ValueError('Displayed bar differs from the adopted clinical projection ' + str(key))
        if not np.isclose(float(r['comparison_fraction']), float(previous[key]['nnls_fraction']), atol=1e-12):
            raise ValueError('Displayed point differs from the frozen previous NNLS ' + str(key))
        if r['nnls_supported'] != 'False' or r['bar_method'] != decision['adopted']:
            raise ValueError('Unexpected support claim or bar method ' + str(key))
    if display['numbers'] != figure_numbers(run, decision, summary, clinical, previous):
        raise ValueError('Caption numbers differ from the source tables')
    return True


def num(value, digits=1):
    return f'{value:.{digits}f}'.replace('-', '−')


def caption_claims(n, a):
    """Qualitative caption statements, each tied to the numbers it summarizes."""
    return {
        'beats same-reference NNLS': n['versus_same_pool']['difference'] < 0 and n['versus_same_pool']['high'] < 0,
        'improves on reproducible-marker NNLS (post hoc)': n['versus_reproducible']['difference'] < 0,
        'higher median than reproducible-marker NNLS': n['median'][a] > n['median']['NNLS_reproducible'],
        'worse than reproducible-marker NNLS in outer fold 3': n['versus_reproducible_fold3']['difference'] > 0,
        'worse than reproducible-marker NNLS on GSE184269': n['unseen'][a] > n['unseen']['NNLS_reproducible'],
        'every state above 1% in some libraries': n['libraries_all_states_above_1pct'] > 0,
        'previous recipe left attempts unassessable': n['incumbent_unassessable'] > 0,
    }


def caption_updates(display):
    n = display['numbers']
    m = n['mean']
    md = n['median']
    cm = n['common_mean']
    a = display['adopted_method']
    failed =[claim for claim, holds in caption_claims(n, a).items() if not holds]
    if failed:
        raise ValueError('Figure 4 caption statements no longer match the benchmark numbers: ' + '; '.join(failed))
    change = list(n['change_from_previous_TV_pp'].values())
    return {
        'C. Colored bars': (
            'C. Colored bars show the supervised encoder–decoder adopted by the pre-specified blood/marrow strategy benchmark '
            '(Supplementary Figure 3); black dots preserve the previous Figure 4 NNLS allocations (mean of three reference fits). '
            f'The encoder–decoder receives measured regional methylation, observed/missing masks and CpG coverage at {display["model_regions"]:,} '
            'candidate regions chosen from fitting references only. Learned stochastic region gates feed an encoder that predicts '
            'parent-lineage and within-parent fractions, so the 17 outputs are nonnegative and sum to 100%. During training only, a decoder '
            'reconstructs the observed methylation from the reference mixture plus a low-rank deviation. Training uses '
            f'{display["training_mixtures"]:,} read-level simulated mixtures of fitting-reference profiles under the 12 clinical coverage '
            'masks, with coverage-dropout augmentation; the stopping epoch '
            f'({display["best_epoch"]}) was chosen on inner held-out donor groups and studies. The displayed model is fit to all '
            f'{display["fitting_profiles"]} fine-labeled profiles from {len(display["fitting_studies"])} studies; GSE35069 and GSE184269 '
            'evaluation profiles are never used for fitting. No patient methylation value or diagnosis chooses regions, epochs or methods.'),
        'C units and grouping.': (
            'C units and grouping. Values are conditional allocations among 17 modeled normal blood/marrow states; for each sample index '
            '1–12, the 17 colored encoder–decoder bars sum to 100%. The previous NNLS estimates also sum to 100% within the same reference '
            'set. Neither is a calibrated whole-sample cell percentage. Nonblood and malignant references are absent; removing the '
            "published model's Other references category does not establish absence of those cells. Light-gray backgrounds are the "
            'encoder–decoder parent totals: colored children sum to those totals. The same gray total is repeated behind each child and '
            'should be counted only once per lineage. These gray backgrounds are not the Nanomix totals in B. Black previous-NNLS dots are '
            'separate predictions and may exceed a gray background. Axes share a scale within a parent lineage and include all bars and dots. '
            'The display combines CD4/CD8 states under T and granulocytes/monocytes under Myeloid. HSC/MPP denotes hematopoietic '
            'stem/multipotent progenitor references. Erythroid progenitors and megakaryocytes are separate; no unsupported macrophage, '
            'dendritic or exhausted T-cell label is inferred from the new taxonomy. The encoder–decoder spreads small allocations across '
            f'many states (every state exceeds 1% in {n["libraries_all_states_above_1pct"]} of 12 libraries); small values are not detections. '
            f'Total-variation distance from the previous NNLS is {min(change):.1f}–{max(change):.1f} percentage points per library. '
            'One final fit is shown; no uncertainty interval is claimed. Previous NNLS reference-fit ranges are exported but not drawn.'),
        'Blood-model evaluation.': (
            'Blood-model evaluation. The original nine-strategy benchmark used three outer '
            'study/donor folds simulated from held-out sorted-cell profiles at the calibrated read-sharing level with the 12 clinical '
            'coverage masks, plus two external sets never used for fitting. The adoption rule was written before any outer-fold prediction: '
            'a candidate had to beat both NNLS comparators (the previous Figure 4 recipe and its marker-selection and NNLS procedure '
            'applied to the benchmark reference pool) in pooled mean and median error, in every outer fold and on the independent '
            'GSE35069 study, without raising macro '
            'false positives by more than 1 percentage point and with all 12 clinical libraries assessable; the lowest pooled mean among '
            f'passing candidates was adopted. Of the {n["candidates"]} candidates, {n["passing"]} passed. On {n["attempts"]:,} primary attempts, '
            f'mean (median) fine-resolution error is {m[a]:.1f} ({md[a]:.1f}) percentage points for the encoder–decoder, '
            f'{m["NNLS_same_pool"]:.1f} ({md["NNLS_same_pool"]:.1f}) for same-reference NNLS and {m["NNLS_incumbent"]:.1f} '
            f'({md["NNLS_incumbent"]:.1f}) for the previous recipe (paired mask-bootstrap difference versus same-reference NNLS '
            f'{num(n["versus_same_pool"]["difference"])} percentage points; 95% CI {num(n["versus_same_pool"]["low"])} to '
            f'{num(n["versus_same_pool"]["high"])}). The previous recipe could not assess {n["incumbent_unassessable"]} of these attempts; '
            f'on the {n["common_cases"]:,} attempts that every method could assess, mean error is {cm[a]:.1f} for the encoder–decoder, '
            f'{cm["NNLS_same_pool"]:.1f} for same-reference NNLS and {cm["NNLS_incumbent"]:.1f} for the previous recipe. '
            f'NNLS on reproducible markers reached {m["NNLS_reproducible"]:.1f} ({md["NNLS_reproducible"]:.1f}); in a post hoc comparison '
            f'the encoder–decoder improved on it by only {num(-n["versus_reproducible"]["difference"])} percentage points '
            f'(95% CI {num(-n["versus_reproducible"]["high"])} to {num(-n["versus_reproducible"]["low"])}), had a higher median, and was worse '
            f'in outer fold 3 and on GSE184269 unseen donors ({n["unseen"][a]:.1f} versus {n["unseen"]["NNLS_reproducible"]:.1f}). '
            'Errors are total-variation distances over 17 fine states; unassessable attempts count as 100 percentage points. The folds and '
            'external sets were used in earlier development, so this is a developmental comparison of simulated mixtures, not clinical '
            'validation; methods with similar simulated error still disagree on the clinical libraries (clinical projections table).'),
    }


def caption_replacements(display):
    return [
        ('C, exploratory blood-focused NNLS and retrained neural projections',
         'C, exploratory encoder–decoder projections adopted by the pre-specified strategy benchmark, with previous NNLS points'),
        ('The completed retraining report is blood_menet/retrained_20261123/figures/training_and_confusion_matrices.pdf.',
         'The frozen rule, models, held-out errors, every strategy\'s clinical projections and the previous Figure 4 values are in '
         + Path(display['experiment']).relative_to(ROOT).as_posix() + '.'),
    ]


def publish(run=RUN, root=ROOT, runner=subprocess.run):
    import blood_model_selection as selection_api
    sys.path.insert(0, str(root / 'blood_menet/scripts'))
    from autoencoder_nnls_training import display_identity
    run = Path(run).resolve()
    active = root / 'provenance/active_blood_model.json'
    if active.exists() and Path(load_json(active)['experiment']).resolve() == run:
        check_stamp(load_json(active)['decision'])
        checked_decision(run)
        print('This benchmark decision is already displayed. Rebuild with Fig4/make_figure4.sh.')
        return
    checked_decision(run)
    record, _, _ = frozen_incumbent(run)
    if display_identity(root) != record['display_identity']:
        raise ValueError('Figure 4C changed since the previous values were frozen; run freeze against the current figure first')
    paper = Path(root).resolve().parent
    if not (paper / 'Supp3' / SUPPLEMENT.name).exists():
        raise ValueError('Supplementary Figure 3 (the strategy benchmark) must be rendered before Figure 4C cites it')
    files = transaction_files(root, selection_api.FILES)
    backup = publication(run) / ('figure_update_backup_' + now().replace(':', '').replace('.', ''))
    backup.mkdir(parents=True)
    original = {}
    for name, path in files.items():
        original[name] = path.exists()
        if path.exists():
            target = backup / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    write_json(backup / 'manifest.json', dict(created_at=now(), paper=str(paper), files=original,
                                              steps=['/'.join([folder, 'scripts', name]) for folder, name in STEPS]))
    try:
        write_json(active, dict(kind=KIND, selected_at=now(), experiment=str(run), decision=stamp(run / 'provenance/decision.json')))
        for folder, name in STEPS:
            runner([sys.executable, str(paper / folder / 'scripts' / name)], check=True, cwd=paper)
        record_publication(run, root, backup=backup)
        print('Figure 4C now displays', load_json(run / 'provenance/decision.json')['adopted'])
    except BaseException:
        restore_files(backup, paper, original)
        write_json(publication(run) / 'figure_update.json', dict(status='rolled_back', completed_at=now(), backup=str(backup)))
        raise


def record_publication(run, root=ROOT, backup=None):
    """Keep the rollback target and selection date when a later validated build refreshes the files."""
    path = publication(run) / 'figure_update.json'
    if backup is None:
        if not path.is_file():
            return
        record = load_json(path)
        if record['status'] != 'published':
            return
    else:
        record = dict(status='published', completed_at=now(), backup=str(backup),
                      steps=[f'{folder}/scripts/{name}' for folder, name in STEPS])
    supplement = root.parent / 'Supp3'
    main_outputs = ['Figure_4.pdf', 'Figure_4.svg', 'Figure_4.png', 'Supplementary_Table_Figure_4.csv',
                    'legends/Figure_4_caption.txt', 'index.html']
    record.update(last_verified_at=now(), validation=stamp(root / 'provenance/validation.json'),
                  supplement_validation=stamp(supplement / 'provenance/validation.json'),
                  artifacts=[stamp(root / name) for name in main_outputs]
                            + [stamp(supplement / name) for name in SUPPLEMENT_FILES[:6]])
    write_json(path, record)


def transaction_files(root, figure_files):
    """Every Figure 4 and Supplementary Figure 3 output a publish transaction may rewrite, keyed relative to Paper."""
    root = Path(root).resolve()
    paper = root.parent
    paths = [root / n for n in figure_files] + [paper / 'Supp3' / n for n in SUPPLEMENT_FILES]
    return {p.relative_to(paper).as_posix(): p for p in paths}


def restore_files(backup, paper, files):
    for name, existed in files.items():
        path = Path(paper) / name
        if existed:
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(Path(backup) / name, path)
        elif path.exists():
            path.unlink()


def restore(run=RUN, root=ROOT):
    """Return Figure 4 and Supplementary Figure 3 to the files saved by the most recent publish transaction."""
    backups = sorted(publication(run).glob('figure_update_backup_*'))
    if not backups:
        raise ValueError('No publication backup exists')
    manifest = load_json(backups[-1] / 'manifest.json')
    restore_files(backups[-1], manifest['paper'], manifest['files'])
    write_json(publication(run) / 'figure_update.json', dict(status='restored_previous_figure', completed_at=now(), backup=str(backups[-1])))
    print('Restored Figure 4 and Supplementary Figure 3 files from', backups[-1])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('action', choices=['freeze', 'check', 'publish', 'restore'])
    parser.add_argument('--run', type=Path, default=RUN)
    args = parser.parse_args()
    if args.action == 'freeze':
        freeze(args.run)
    elif args.action == 'check':
        _, decision, _, _ = checked_decision(args.run)
        print('Frozen rule verified; adopted:', decision['adopted'])
    elif args.action == 'publish':
        publish(args.run)
    else:
        restore(args.run)
