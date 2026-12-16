#!/usr/bin/env python
"""Score frozen predictions, apply the pre-specified decision rule and export source tables."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import core  # noqa: E402
import evaluate  # noqa: E402
from run_benchmark import CANDIDATES, COMPARATORS, METHODS, PARTITIONS  # noqa: E402

OUTER = ['outer_fold1', 'outer_fold2', 'outer_fold3']
LABELS = {
    'NNLS_incumbent': 'Incumbent NNLS (frozen Figure 4 recipe)',
    'NNLS_same_pool': 'NNLS, incumbent markers, same references',
    'NNLS_reproducible': 'NNLS, reproducible markers',
    'NNLS_platform_offset': 'NNLS + platform offset',
    'BRM': 'Read-level Bayesian mixture',
    'BRM_NN_hybrid': 'Bayesian + neural residual hybrid',
    'encoder_decoder': 'Supervised encoder-decoder',
    'encoder_decoder_selected_NNLS': 'Encoder-decoder-gated NNLS',
    'encoder_decoder_targeted': 'Encoder-decoder, targeted augmentation',
}


def load_predictions(out):
    sets = []
    for path in sorted((out / 'predictions').glob('*.npz')):
        name, partition, regime = path.stem.split('__')
        with np.load(path, allow_pickle=False) as z:
            sets.append(dict(name=name, partition=partition, regime=regime, path=path,
                             arrays={k: z[k] for k in z.files}))
    return sets


def score(sets, classes):
    rows, cells = [], []
    for s in sets:
        if s['regime'] == 'measured':
            continue
        a = s['arrays']
        data = dict(y=a['y'], mask=a['mask'])
        represented_all = np.ones(len(a['y']), bool)
        for m in METHODS:
            ok = np.isfinite(a['pred_' + m]).all(1) & ~np.any((a['y'] > 1e-8) & ~a['supported_' + m][None], 1)
            represented_all &= ok
        for m in METHODS:
            lower = a['lower_BRM'] if m == 'BRM' else None
            upper = a['upper_BRM'] if m == 'BRM' else None
            extra = dict(common_case=represented_all, observed_regions=a['observed_regions_universe'])
            if 'rho_draw' in a:
                extra['simulated_rho'] = a['rho_draw']
            r, c = core.score_predictions(m, s['regime'], s['partition'], data, a['pred_' + m], classes,
                                          a['supported_' + m], lower, upper, extra)
            rows += r
            cells += c
    rows = pd.DataFrame(rows)
    cells = pd.DataFrame(cells)
    pooled_rows = rows[rows.partition.isin(OUTER)].assign(partition='outer_pooled')
    pooled_cells = cells[cells.partition.isin(OUTER)].assign(partition='outer_pooled')
    return pd.concat([rows, pooled_rows], ignore_index=True), pd.concat([cells, pooled_cells], ignore_index=True)


def common_case_summary(rows):
    out = []
    for (m, regime, partition), g in rows[rows.common_case].groupby(['method', 'regime', 'partition']):
        out.append(dict(method=m, regime=regime, partition=partition, common_cases=len(g),
                        common_mean_TV_pp=100 * g.fine_TV.mean(), common_median_TV_pp=100 * g.fine_TV.median(),
                        common_mean_broad_TV_pp=100 * g.broad_TV.mean()))
    return pd.DataFrame(out)


def clinical(sets, classes):
    rows, assessable = [], {}
    for s in sets:
        if s['regime'] != 'measured':
            continue
        a = s['arrays']
        patient = core.load_patients()
        for m in METHODS:
            pred = a['pred_' + m]
            assessable[m] = bool(np.isfinite(pred).all())
            for i, sample in enumerate(patient['samples']):
                for k, c in enumerate(classes):
                    rows.append(dict(method=m, sample=sample, cell_type=c, fraction=float(pred[i, k]),
                                     assessable=bool(np.isfinite(pred[i]).all()), supported=bool(a['supported_' + m][k]),
                                     observed_regions_BRM=int(a['regions_BRM'][i]), BRM_rho=float(a['rho_BRM'][i]),
                                     BRM_lower90=float(a['lower_BRM'][i, k]), BRM_upper90=float(a['upper_BRM'][i, k])))
    return pd.DataFrame(rows), assessable


def tuning_tables(out):
    grid, neural_rows, hybrid_rows = [], [], []
    for name in PARTITIONS:
        if not (out / 'models' / name / 'encoder_decoder.json').exists():
            continue
        t = core.load_json(out / 'models' / name / 'tuning.json')
        for g in t['grid']:
            grid.append(dict(partition=name, method=g['method'], panel=g['panel'], lam=g['lam'], outlier=g['outlier'],
                             inner_mean_TV_pp=g['mean_TV_pp'], inner_median_TV_pp=g['median_TV_pp'],
                             replicates=len(g['replicate_mean_TV_pp']),
                             selected=(g['method'] == 'NNLS' and g['panel'] == f'reproducible_{t["NNLS_reproducible"]["quota"]}')
                             or (g['method'] == 'NNLS_platform_offset' and g['panel'] == f'reproducible_{t["NNLS_platform_offset"]["quota"]}')
                             or (g['method'] == 'BRM' and g['panel'] == f'reproducible_{t["BRM"]["quota"]}'
                                 and g['lam'] == t['BRM']['lam'] and g['outlier'] == t['BRM']['outlier'])))
        e = core.load_json(out / 'models' / name / 'encoder_decoder.json')
        for variant in ('encoder_decoder', 'encoder_decoder_targeted'):
            for h in e[variant]['inner_history']:
                neural_rows.append(dict(partition=name, variant=variant, stage='inner', epoch=h['epoch'],
                                        validation_mean_TV_pp=100 * h['validation_mean_TV'] if 'validation_mean_TV' in h else np.nan,
                                        train_cross_entropy=h['train_cross_entropy'], train_reconstruction=h['train_reconstruction'],
                                        open_gate_fraction=h['open_gate_fraction'], mean_open_probability=h['mean_open_probability'],
                                        inner_NNLS_mean_TV_pp=e['inner_validation_NNLS_mean_TV_pp'], best_epoch=e[variant]['best_epoch']))
        h = core.load_json(out / 'models' / name / 'hybrid.json')
        hybrid_rows.append(dict(partition=name, best_epoch=h['best_epoch'], training_mixtures=h['training_mixtures'],
                                validation_BRM_mean_TV_pp=h['validation_BRM_mean_TV_pp'],
                                validation_NNLS_mean_TV_pp=h['validation_NNLS_mean_TV_pp'],
                                validation_hybrid_best_TV_pp=100 * min(r.get('validation_mean_TV', np.inf) for r in h['history'])))
    return pd.DataFrame(grid), pd.DataFrame(neural_rows), pd.DataFrame(hybrid_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--smoke-test', action='store_true', help='skip hash verification (pipeline checks only)')
    args = parser.parse_args()
    out = args.output.resolve()
    rule = core.load_json(out / 'provenance' / 'decision_rule.json')
    if not args.smoke_test:
        for item in rule['frozen_models'] + rule['code']:
            core.verify(item)
    ref = core.load_references()
    classes = core.class_list(ref)
    sets = load_predictions(out)
    rows, cells = score(sets, classes)
    summary = evaluate.summarize(rows, cells)
    summary = summary.merge(common_case_summary(rows), on=['method', 'regime', 'partition'], how='left')
    summary['label'] = summary.method.map(LABELS)
    types = evaluate.per_type(cells[cells.partition.isin(['outer_pooled', 'GSE35069_independent_study', 'GSE184269_unseen_donors'])])
    boot = pd.DataFrame([evaluate.mask_bootstrap(rows, m, c, regime, OUTER)
                         for regime in ('read', 'legacy') for m in CANDIDATES + ['NNLS_incumbent'] for c in COMPARATORS if m != c])
    projections, assessable = clinical(sets, classes)
    decision = evaluate.decide(summary, assessable, CANDIDATES)
    decision.update(completed_at=core.now(), decision_rule=core.stamp(out / 'provenance' / 'decision_rule.json'),
                    clinical_assessable=assessable, comparators=COMPARATORS)
    grid, neural_rows, hybrid_rows = tuning_tables(out)
    folder = out / 'source_data'
    folder.mkdir(exist_ok=True)
    tables = dict(strategy_summary=summary, per_type=types, paired_bootstrap=boot, clinical_projections=projections,
                  inner_tuning=grid, encoder_decoder_training=neural_rows, hybrid_training=hybrid_rows,
                  heldout_mixtures=rows[rows.regime.isin(['read', 'legacy']) & (rows.partition != 'outer_pooled')])
    for name, table in tables.items():
        table.to_csv(folder / f'{name}.tsv', sep='\t', index=False, float_format='%.6g')
    decision['outputs'] = [core.stamp(folder / f'{n}.tsv') for n in tables]
    core.write_json(out / 'provenance' / 'decision.json', decision)
    show = summary[(summary.regime == 'read') & summary.partition.isin(OUTER + ['outer_pooled', 'GSE35069_independent_study', 'GSE184269_unseen_donors'])]
    pivot = show.pivot_table(index='method', columns='partition', values='mean_TV_pp').reindex(METHODS)
    print('Mean fine TV (pp), read-level simulation:\n', pivot.round(2).to_string())
    leg = summary[(summary.regime == 'legacy') & (summary.partition == 'outer_pooled')].set_index('method').reindex(METHODS)
    print('\nLegacy simulation, pooled outer folds (mean/median TV pp):\n', leg[['mean_TV_pp', 'median_TV_pp']].round(2).to_string())
    pooled = summary[(summary.regime == 'read') & (summary.partition == 'outer_pooled')].set_index('method').reindex(METHODS)
    print('\nPrimary pooled (read):\n', pooled[['mean_TV_pp', 'median_TV_pp', 'macro_FPR_pct', 'mean_broad_TV_pp', 'common_mean_TV_pp', 'assessable', 'attempts']].round(2).to_string())
    print('\nDecision:')
    for c in decision['candidates']:
        print(f"  {c['method']:32s} surpasses NNLS: {c['surpasses_NNLS']}  " + ', '.join(f'{k}={v}' for k, v in c['gates'].items()))
    print('  adopted:', decision['adopted'])


if __name__ == '__main__':
    main()
