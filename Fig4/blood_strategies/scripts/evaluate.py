"""Summaries and the pre-specified Figure 4C adoption rule for the strategy benchmark."""
from __future__ import annotations

import numpy as np
import pandas as pd

from core import FALSE_POSITIVE_LEVEL

COMPARATORS = ('NNLS_incumbent', 'NNLS_same_pool')
PRIMARY_REGIME = 'read'
EXTERNAL_GATE = 'GSE35069_independent_study'

DECISION_RULE = {
    'primary_set': 'Outer study/donor folds 0-2; read-level simulation at the clinically calibrated rho; '
                   'mixtures restricted to cell types represented in the fitting references',
    'comparators': list(COMPARATORS),
    'gates': [
        'Lower mean fine-resolution total-variation error than both comparators',
        'Lower median fine-resolution total-variation error than both comparators',
        'Lower mean fine-resolution error than both comparators in each outer fold',
        'Macro absent-type false-positive rate (>5% allocation) not higher than either comparator by more than 1 percentage point',
        'Lower mean fine-resolution error than both comparators on the independent GSE35069 study (read-level simulation)',
        'All 12 clinical libraries assessable',
    ],
    'reported_not_gating': ['legacy CpG-independent simulation', 'rho sensitivity (half and double)', 'broad-lineage error',
                            'per-type error and false positives', '90% interval coverage', 'GSE184269 unseen donors',
                            'Codex-style attempts including unrepresented cell types (scored 100 percentage points)',
                            'coverage-mask cluster bootstrap of paired differences'],
    'tie_break': 'If several strategies pass, the lowest primary mean error is adopted; NNLS remains shown as comparison points',
}


def summarize(rows, cells):
    mix = pd.DataFrame(rows)
    cell = pd.DataFrame(cells)
    keys = ['method', 'regime', 'partition']
    out = []
    for key, g in mix.groupby(keys):
        c = cell[(cell.method == key[0]) & (cell.regime == key[1]) & (cell.partition == key[2]) & cell.assessable]
        absent = c[c.true_fraction == 0]
        present = c[c.true_fraction > 0]
        fpr = absent.groupby('cell_type').apply(lambda d: float((d.predicted_fraction > FALSE_POSITIVE_LEVEL).mean()), include_groups=False)
        mae = present.groupby('cell_type').apply(lambda d: float((d.predicted_fraction - d.true_fraction).abs().mean()), include_groups=False)
        row = dict(zip(keys, key), attempts=len(g), assessable=int(g.assessable.sum()),
                   mean_TV_pp=100 * g.fine_TV.mean(), median_TV_pp=100 * g.fine_TV.median(),
                   p90_TV_pp=100 * g.fine_TV.quantile(0.9), mean_broad_TV_pp=100 * g.broad_TV.mean(),
                   median_broad_TV_pp=100 * g.broad_TV.median(),
                   macro_FPR_pct=100 * float(fpr.mean()) if len(fpr) else np.nan,
                   macro_present_MAE_pp=100 * float(mae.mean()) if len(mae) else np.nan)
        if 'lower90' in c.columns and c['lower90'].notna().any():
            cc = c[c['lower90'].notna()]
            covered = (cc.lower90 - 0.005 <= cc.true_fraction) & (cc.true_fraction <= cc.upper90 + 0.005)
            row['interval90_coverage_pct'] = 100 * float(covered.mean())
            pos = cc.true_fraction > 0
            row['interval90_coverage_present_pct'] = 100 * float(covered[pos].mean()) if pos.any() else np.nan
            row['interval90_mean_width_pp'] = 100 * float((cc.upper90 - cc.lower90).mean())
        out.append(row)
    return pd.DataFrame(out)


def per_type(cells):
    c = pd.DataFrame(cells)
    c = c[c.assessable]
    rows = []
    for (method, regime, partition, cell_type), g in c.groupby(['method', 'regime', 'partition', 'cell_type']):
        pos, neg = g[g.true_fraction > 0], g[g.true_fraction == 0]
        rows.append(dict(method=method, regime=regime, partition=partition, cell_type=cell_type,
                         positive_cases=len(pos), absent_cases=len(neg),
                         positive_MAE_pp=100 * float((pos.predicted_fraction - pos.true_fraction).abs().mean()) if len(pos) else np.nan,
                         positive_bias_pp=100 * float((pos.predicted_fraction - pos.true_fraction).mean()) if len(pos) else np.nan,
                         absent_FPR_pct=100 * float((neg.predicted_fraction > FALSE_POSITIVE_LEVEL).mean()) if len(neg) else np.nan,
                         absent_mean_allocation_pp=100 * float(neg.predicted_fraction.mean()) if len(neg) else np.nan))
    return pd.DataFrame(rows)


def mask_bootstrap(rows, method, comparator, regime, partitions, replicates=2000, seed=0):
    """Paired mean-difference CI resampling the 12 coverage masks within each outer fold."""
    mix = pd.DataFrame(rows)
    a = mix[(mix.method == method) & (mix.regime == regime) & mix.partition.isin(partitions)]
    b = mix[(mix.method == comparator) & (mix.regime == regime) & mix.partition.isin(partitions)]
    merged = a.merge(b, on=['partition', 'case', 'coverage_sample'], suffixes=('', '_c'))
    merged['diff'] = merged.fine_TV - merged.fine_TV_c
    rng = np.random.default_rng(seed)
    groups = {k: g['diff'].to_numpy() for k, g in merged.groupby(['partition', 'coverage_sample'])}
    by_part = {}
    for (p, s), v in groups.items():
        by_part.setdefault(p, []).append(v)
    stats = []
    for _ in range(replicates):
        sample = []
        for p, blocks in by_part.items():
            pick = rng.integers(0, len(blocks), len(blocks))
            sample.extend(blocks[i] for i in pick)
        stats.append(np.concatenate(sample).mean())
    stats = np.array(stats) * 100
    return dict(method=method, comparator=comparator, regime=regime, mean_difference_pp=100 * float(merged['diff'].mean()),
                ci95_low_pp=float(np.quantile(stats, 0.025)), ci95_high_pp=float(np.quantile(stats, 0.975)),
                fraction_of_mixtures_improved=float((merged['diff'] < 0).mean()), paired_mixtures=len(merged))


def decide(summary, clinical_assessable, candidates):
    s = summary.set_index(['method', 'regime', 'partition'])
    folds = sorted(p for p in s.index.get_level_values('partition').unique() if p.startswith('outer_fold'))
    out = []
    for method in candidates:
        gates = {}
        primary = pd.concat([s.loc[(m, PRIMARY_REGIME, 'outer_pooled')].to_frame().T.assign(method=m)
                             for m in (method,) + COMPARATORS])
        primary = primary.set_index('method')
        gates['mean_below_both'] = all(primary.loc[method, 'mean_TV_pp'] < primary.loc[c, 'mean_TV_pp'] for c in COMPARATORS)
        gates['median_below_both'] = all(primary.loc[method, 'median_TV_pp'] < primary.loc[c, 'median_TV_pp'] for c in COMPARATORS)
        gates['every_fold_mean_below_both'] = all(
            s.loc[(method, PRIMARY_REGIME, f), 'mean_TV_pp'] < s.loc[(c, PRIMARY_REGIME, f), 'mean_TV_pp']
            for f in folds for c in COMPARATORS)
        gates['false_positive_noninferior'] = all(
            primary.loc[method, 'macro_FPR_pct'] <= primary.loc[c, 'macro_FPR_pct'] + 1.0 for c in COMPARATORS)
        gates['independent_study_mean_below_both'] = all(
            s.loc[(method, PRIMARY_REGIME, EXTERNAL_GATE), 'mean_TV_pp'] < s.loc[(c, PRIMARY_REGIME, EXTERNAL_GATE), 'mean_TV_pp']
            for c in COMPARATORS)
        gates['all_clinical_libraries_assessable'] = bool(clinical_assessable.get(method, False))
        out.append(dict(method=method, gates=gates, surpasses_NNLS=all(gates.values()),
                        primary_mean_TV_pp=float(primary.loc[method, 'mean_TV_pp'])))
    winners = [r for r in out if r['surpasses_NNLS']]
    adopted = min(winners, key=lambda r: r['primary_mean_TV_pp'])['method'] if winners else None
    return dict(rule=DECISION_RULE, candidates=out, adopted=adopted)
