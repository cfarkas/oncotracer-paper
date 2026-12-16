#!/usr/bin/env python
"""Post hoc paired comparisons reported beside the frozen decision (never used to adopt a strategy).

The pre-specified rule compares candidates with the two incumbent-marker NNLS comparators.  Because
several candidates passed, readers also need each candidate against the best simple alternative,
NNLS on reproducible markers, and every held-out set separately.  Mask-cluster bootstrap as in
evaluate.mask_bootstrap (2,000 resamples of the 12 coverage masks within each held-out set).
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import core  # noqa: E402
import evaluate  # noqa: E402
from run_benchmark import METHODS  # noqa: E402

OUTER = ['outer_fold1', 'outer_fold2', 'outer_fold3']
EXTERNAL = ['GSE35069_independent_study', 'GSE184269_unseen_donors']
REFERENCE = 'NNLS_reproducible'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    out = parser.parse_args().output.resolve()
    rule = core.load_json(out / 'provenance' / 'decision_rule.json')
    for item in rule['frozen_models'] + rule['code']:
        core.verify(item)
    decision = core.load_json(out / 'provenance' / 'decision.json')
    source = out / 'source_data' / 'heldout_mixtures.tsv'
    rows = pd.read_csv(source, sep='\t')
    adopted = decision['adopted']
    results = []
    for regime in ('read', 'legacy'):
        for method in METHODS:
            if method != REFERENCE:
                results.append(dict(scope='outer_pooled', **evaluate.mask_bootstrap(rows, method, REFERENCE, regime, OUTER)))
        if adopted:
            for comparator in [m for m in METHODS if m != adopted]:
                for scope in OUTER + EXTERNAL:
                    results.append(dict(scope=scope, **evaluate.mask_bootstrap(rows, adopted, comparator, regime, [scope])))
    table = pd.DataFrame(results).assign(analysis='post_hoc_not_used_for_adoption')
    target = out / 'source_data' / 'posthoc_paired_bootstrap.tsv'
    table.to_csv(target, sep='\t', index=False, float_format='%.6g')
    core.write_json(out / 'provenance' / 'posthoc.json', dict(
        completed_at=core.now(), script=core.stamp(Path(__file__)), decision=core.stamp(out / 'provenance' / 'decision.json'),
        source=core.stamp(source), output=core.stamp(target), reference=REFERENCE, adopted=adopted,
        note='Post hoc; the adoption decision is the frozen rule in decision_rule.json and is not changed by these comparisons.'))
    view = table[(table.scope == 'outer_pooled') & (table.comparator == REFERENCE)]
    print(view[['method', 'regime', 'mean_difference_pp', 'ci95_low_pp', 'ci95_high_pp', 'fraction_of_mixtures_improved']].round(2).to_string(index=False))
    if adopted:
        per = table[(table.method == adopted) & table.comparator.isin(['NNLS_same_pool', REFERENCE]) & (table.regime == 'read')]
        print(per[['comparator', 'scope', 'mean_difference_pp', 'ci95_low_pp', 'ci95_high_pp']].round(2).to_string(index=False))


if __name__ == '__main__':
    main()
