"""Check the selected motifs without using any new significance threshold."""
import numpy as np
import pandas as pd
import match_sites as ms
from inputs import OUT8, MODELS, pool
from contrasts import OUT, META, CASES, LOCAL, MARKS, arrays, fitted
from domain_positions import test


def nonoverlapping(index):
    return ms.one(index, exclude=True)[0]


def run():
    results = pd.read_table(OUT/'contrasts.tsv').query('q < .05 or q_near < .05 or q_distant < .05').reset_index(drop=True)
    patient = pd.read_table(OUT8/'example_AML_methylation.tsv').drop_duplicates('unit')
    omit_etp = ~META.unit.isin(patient.loc[patient.group.eq('ETP-ALL'), 'unit']).to_numpy()
    assert (CASES & ~omit_etp).sum() == 1
    ms.setup()
    # Re-match after excluding every 200-bp window touching the original
    # ChIP-supported CTCF windows. CTCF itself is the comparator.
    indices = MODELS.index[MODELS.matrix.isin(results.query('symbol!="CTCF"').matrix)]
    with pool(8) as workers:
        lookup = {(q['matrix'], q['design'], q['track']): q
                  for rows in workers.map(nonoverlapping, indices) for q in rows}
    checks, gaps = [], []
    for r in results.itertuples():
        mark = MARKS.index(r.mark)
        gap = -np.diff(arrays(r)[0][:,:,mark], axis=1).ravel()
        gaps.append(gap)
        jackknife = [fitted(gap, CASES & (np.arange(len(META)) != i)) for i in np.flatnonzero(CASES)]
        row = dict(matrix=r.matrix, symbol=r.symbol, mark=r.mark, design=r.design, track=r.track,
                   estimate_pp=fitted(gap), loo_min_pp=min(jackknife), loo_max_pp=max(jackknife),
                   no_ETP_pp=fitted(gap, CASES & omit_etp), equal_site_pp=r.equal_pp,
                   local_pp=r.local_pp, public_pp=r.public_pp)
        if r.symbol != 'CTCF':
            q = lookup[r.matrix, r.design, r.track]
            row.update(excluding_CTCF_pairs=q['pairs'], excluding_CTCF_eligible=q['eligible'],
                       excluding_CTCF_SMD=q['max_smd'], excluding_CTCF_min_calls=q['min_calls'])
            if q['eligible']:
                data = arrays(r, 'independent_')[0][:,:,mark]
                row['excluding_CTCF_pp'] = fitted(data[:,0]-data[:,1])
        checks.append(row)
    # Independently recalculate the original estimates and exact permutation P.
    for mask in [CASES, CASES & LOCAL]:
        res = test(META[mask].reset_index(drop=True), np.column_stack(gaps)[mask], enumerate_all=True)
        if mask.sum() == CASES.sum():
            np.testing.assert_allclose(res.delta_pp, results.delta_pp)
            np.testing.assert_allclose(res.p, results.p, rtol=1e-8)
        else:
            np.testing.assert_allclose(res.delta_pp, results.local_pp)
            for r, check in zip(res.itertuples(), checks):
                check.update(local_permutations=r.assignments, local_p=r.p)
    df = pd.DataFrame(checks)
    df.to_csv(OUT/'sensitivity.tsv', index=False, sep='\t', float_format='%.12g')
    print('Checked', len(df), 'adjusted interactions or position effects.')


if __name__ == '__main__':
    run()
