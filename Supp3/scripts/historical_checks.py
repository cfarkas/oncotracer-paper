"""Independent reproduction of the original nine-method blood benchmark. Absolute inputs are set by configure()."""
import argparse
import html
import json
import struct
import subprocess
import sys
import tempfile
import traceback
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
RENDERER = HERE.parent / '06_render.py'
PAPER = SUPP = OUT = FIG4 = RECORD = core = evaluate = None
OUTER = ['outer_fold1', 'outer_fold2', 'outer_fold3']
INDEPENDENT, UNSEEN = 'GSE35069_independent_study', 'GSE184269_unseen_donors'
SIMPLE, SAME, PREVIOUS, GATED = 'NNLS_reproducible', 'NNLS_same_pool', 'NNLS_incumbent', 'encoder_decoder_selected_NNLS'
ELIGIBLE_ROLES = ['train', 'auxiliary_fine_reference']
PAGE_PT = (1584.0, 2232.0)   # 22 x 31 in
PNG_PX = (6600, 9300)        # 300 dpi
DISPLAY_KIND = 'blood_strategy_benchmark_v1'
SHOWN = 'Figure 4C now displays its final-model clinical projections'
NOT_SHOWN = 'Figure 4C has not yet been rebuilt with the adopted strategy.'
DERIVATIONS = ['lookup', 'decision_gate', 'decision_adopted', 'difference_vs_same_pool', 'clinical_pairwise_TV',
               'change_from_previous', 'count_states_above_1pct', 'reference_support', 'requested_series']


def configure(paper, output=None):
    """PAPER/Supp3 holds the native MEnet/Nanomix files; OUT (default PAPER/Supp3) holds the rendered supplement."""
    global PAPER, SUPP, OUT, FIG4, RECORD, core, evaluate
    PAPER = Path(paper).resolve()
    SUPP = PAPER / 'Supp3'
    OUT = Path(output).resolve() if output else SUPP
    FIG4 = PAPER / 'Fig4'
    RECORD = OUT / 'provenance' / 'validation.json'
    sys.path.insert(0, str(FIG4 / 'blood_strategies' / 'scripts'))
    import core as core_module
    import evaluate as evaluate_module
    core, evaluate = core_module, evaluate_module


def rel(path):
    path = Path(path).resolve()
    try:
        return path.relative_to(PAPER).as_posix()
    except ValueError:
        return str(path)


def num(value, sign=False):
    return (f'{value:+.1f}' if sign else f'{value:.1f}').replace('-', '−')


def listing(items):
    items = list(items)
    return ''.join(items) if len(items) <= 1 else ', '.join(items[:-1]) + ' and ' + items[-1]


def tv_pp(a, b):
    return 50 * float(np.abs(np.asarray(a, float) - np.asarray(b, float)).sum())


def one(table, **key):
    hit = table
    for k, v in key.items():
        hit = hit[hit[k] == v]
    if len(hit) != 1:
        raise AssertionError(f'Expected one source row for {key}, found {len(hit)}')
    return hit.iloc[0]


def matching(table, key):
    """Rows whose columns equal the key (numbers compared numerically, everything else as text)."""
    mask = np.ones(len(table), bool)
    for k, v in key.items():
        if k not in table.columns:
            return table.iloc[0:0]
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            mask &= np.isclose(pd.to_numeric(table[k], errors='coerce').to_numpy(float), v)
        else:
            mask &= (table[k].astype(str) == str(v)).to_numpy()
    return table[mask]


def same_value(recorded, expected):
    if isinstance(expected, str):
        return recorded == expected
    expected = float(expected)
    if recorded == 'NA':
        return not np.isfinite(expected)
    return bool(np.isfinite(expected) and np.isclose(float(recorded), expected, rtol=1e-8, atol=1e-9))


class Checks:
    """Named checks that stop at the first failure, and the scientific files they read (path -> stamp)."""

    def __init__(self):
        self.results, self.sources = [], {}

    def __call__(self, name, ok, detail=None):
        self.results.append(dict(check=name, passed=bool(ok)))
        if not ok:
            raise AssertionError(name + ('' if detail is None else f': {detail}'))

    def source(self, path):
        path = str(Path(path).resolve())
        if path not in self.sources:
            self.sources[path] = core.stamp(path)
        return self.sources[path]

    def verify(self, item, name=None):
        self(name or 'Unchanged ' + rel(item['path']), self.source(item['path'])['sha256'] == item['sha256'])

    def json(self, path):
        self.source(path)
        return core.load_json(path)

    def table(self, path):
        self.source(path)
        return pd.read_csv(path, sep='\t')


def display_state(run, adopted):
    display = core.load_json(FIG4 / 'provenance/blood_model_display.json')
    if display.get('kind') == 'cohort_method_selection':
        decision = core.load_json(FIG4/'read_attention/source_data/decision.json')
        shown = (display['adopted_method']==adopted==decision['blood']
                 and Path(display['historical_run']).resolve()==run.resolve()
                 and core.sha256(display['acceptance_decision']['path'])==display['acceptance_decision']['sha256'])
    else:
        shown = (display.get('kind')==DISPLAY_KIND and display.get('adopted_method')==adopted
                 and Path(display['experiment']).resolve()==run.resolve())
    return 'adopted_displayed' if shown else 'not_yet_displayed'


def native_evidence(check):
    path = SUPP / 'provenance/native_evidence_validation.json'
    native = check.json(path)
    check('Native MEnet/Nanomix evidence validation passed (kept in Supp3; read by Figure 4)',
          native['status'] == 'passed' and native['checks'] >= 1200 and not native['biological_accuracy_validated'])
    for item in [native['script']] + native['inputs']:
        check.verify(item)


def frozen_rule(check, run):
    path = run / 'provenance/decision_rule.json'
    rule = check.json(path)
    check('Adoption rule written before any outer-fold result existed', rule['outer_results_existed'] is False)
    check('Frozen comparators are the decision comparators', tuple(rule['comparators']) == tuple(evaluate.COMPARATORS))
    for item in rule['code'] + rule['frozen_models']:
        check.verify(item)
    predictions = [p for p in (run / 'predictions').iterdir() if p.is_file()]
    check('Every held-out prediction file postdates the frozen rule',
          len(predictions) > 0 and all(p.stat().st_mtime_ns > path.stat().st_mtime_ns for p in predictions))
    decision = check.json(run / 'provenance/decision.json')
    check('Decision applied this frozen rule file', decision['decision_rule']['sha256'] == check.source(path)['sha256'])
    check('Decision completed after the rule was written', decision['completed_at'] > rule['written_at'])
    for item in decision['outputs']:
        check.verify(item)
    posthoc = check.json(run / 'provenance/posthoc.json')
    for key in ['script', 'decision', 'source', 'output']:
        check.verify(posthoc[key])
    check('Post hoc comparisons did not change the adoption', posthoc['adopted'] == decision['adopted'])
    return rule, decision


def decision_reproduced(check, rule, decision, summary, clinical):
    cells = clinical['cell_type'].nunique() * clinical['sample'].nunique()
    assessable = {m: bool(len(g) == cells and np.isfinite(g.fraction.to_numpy(float)).all()) for m, g in clinical.groupby('method')}
    check('Clinical assessability recomputed from the projections', assessable == decision['clinical_assessable'])
    check('Frozen candidates are the decided candidates', list(rule['candidates']) == [c['method'] for c in decision['candidates']])
    again = evaluate.decide(summary, assessable, list(rule['candidates']))
    recorded = {c['method']: c for c in decision['candidates']}
    for c in again['candidates']:
        r = recorded[c['method']]
        check(f'Gates reproduced: {c["method"]}',
              {g: bool(v) for g, v in c['gates'].items()} == r['gates'] and bool(c['surpasses_NNLS']) == r['surpasses_NNLS'])
    check('Adopted strategy reproduced', decision['adopted'] is not None and again['adopted'] == decision['adopted'])


def summary_reproduced(check, summary, mixtures):
    keys = ['method', 'regime', 'partition']
    rows = pd.concat([mixtures, mixtures[mixtures.partition.isin(OUTER)].assign(partition='outer_pooled')])
    s = summary.set_index(keys)
    compared = 0
    for key, g in rows.groupby(keys):
        check('Summary row exists: ' + '/'.join(key), key in s.index)
        r = s.loc[key]
        common = g[g.common_case]
        expected = dict(attempts=len(g), assessable=int(g.assessable.sum()), mean_TV_pp=100 * g.fine_TV.mean(),
                        median_TV_pp=100 * g.fine_TV.median(), common_cases=len(common),
                        common_mean_TV_pp=100 * common.fine_TV.mean(), common_median_TV_pp=100 * common.fine_TV.median())
        bad = {k: (float(r[k]), v) for k, v in expected.items()
               if not np.isclose(float(r[k]), v, rtol=0, atol=2e-4, equal_nan=True)}
        check('Summary recomputed from held-out mixtures: ' + '/'.join(key), not bad, bad)
        compared += 1
    expected_rows = len(summary[summary.regime.isin(mixtures.regime.unique())])
    check('Every read/legacy summary row recomputed', compared == expected_rows and compared >= 100, (compared, expected_rows))


def bootstraps_reproduced(check, mixtures, paired, posthoc, methods, adopted):
    """Means and intervals are recomputed (tolerance 0.002 pp).  heldout_mixtures.tsv stores errors to 6 significant digits,
    which can turn near-ties into ties, so the recorded fraction of improved mixtures (computed at full precision for the
    pre-specified table) must lie between the fractions with differences below -1e-6 and below +1e-6."""
    columns = ['mean_difference_pp', 'ci95_low_pp', 'ci95_high_pp']

    def agree(row, method, comparator, partitions):
        result = evaluate.mask_bootstrap(mixtures, method, comparator, 'read', partitions)
        pick = lambda m: mixtures[(mixtures.method == m) & (mixtures.regime == 'read') & mixtures.partition.isin(partitions)]
        merged = pick(method).merge(pick(comparator), on=['partition', 'case', 'coverage_sample'], suffixes=('', '_c'))
        diff = (merged.fine_TV - merged.fine_TV_c).to_numpy()
        low, high = float((diff < -1e-6).mean()), float((diff < 1e-6).mean())
        return (int(row['paired_mixtures']) == result['paired_mixtures'] == len(diff)
                and all(np.isclose(float(row[c]), result[c], rtol=0, atol=2e-3) for c in columns)
                and low - 1e-6 <= float(row['fraction_of_mixtures_improved']) <= high + 1e-6)
    for m in methods:
        if m != SAME:
            check(f'Pre-specified paired bootstrap recomputed: {m} vs {SAME}',
                  agree(one(paired, method=m, comparator=SAME, regime='read'), m, SAME, OUTER))
        if m != SIMPLE:
            check(f'Post hoc paired bootstrap recomputed: {m} vs {SIMPLE}',
                  agree(one(posthoc, method=m, comparator=SIMPLE, regime='read', scope='outer_pooled'), m, SIMPLE, OUTER))
    for scope in OUTER + [INDEPENDENT, UNSEEN]:
        check(f'Post hoc paired bootstrap recomputed: {adopted} vs {SIMPLE} in {scope}',
              agree(one(posthoc, method=adopted, comparator=SIMPLE, regime='read', scope=scope), adopted, SIMPLE, [scope]))
    check('Post hoc table is labelled as not used for adoption', (posthoc.analysis == 'post_hoc_not_used_for_adoption').all())


