"""Compare blood methylomes in domains defined without the study labels.

Do not interpret a methylation difference as a change in chromatin contacts.
All contact coordinates are external, including the subtype-specific maps.
"""

import numpy as np
import pandas as pd

from blood_counts import (CACHE, WORK, PUBLIC, STUDY, coords, save,
                          summarize_local, summarize_public)
from blood_tests import permute, public_effect
from domain_maps import B1, B2, MTAB, SETS
from examples import read
from features import LENGTHS
from measure import holm


def collect(d, people):
    """Recount both marks for each map and an equal-width displaced control.

    Shift right by half a domain, or to the left at a chromosome end. The
    shifted windows overlap real domains and check sensitivity to placement.
    """
    lo, hi = coords(d.chr, d.start), coords(d.chr, d.end)
    shift = (hi - lo) // 2
    shift = np.where(d.end + shift <= LENGTHS[d.chr.to_numpy()-1], shift, -shift)
    assert (d.start + shift >= 0).all()
    cuts = np.unique(np.r_[lo, hi, lo+shift, hi+shift])
    grid = np.load(CACHE / 'coordinate_grid.npy', mmap_mode='r')
    ix = np.searchsorted(coords(grid[:, 0], grid[:, 1]), cuts)
    left = cuts.searchsorted([lo, lo+shift])
    right = cuts.searchsorted([hi, hi+shift])
    totals = []
    for person in people.itertuples():
        if person.study == STUDY:
            counts = summarize_local(person.unit, cuts)
        else:
            counts = summarize_public(person.unit, ix)
        totals.append(counts[right] - counts[left])
    x = np.array(totals)
    assert (x >= 0).all() and (x[..., 0] >= x[..., 1:].sum(-1)).all()
    np.savez_compressed(WORK / 'remap_counts.npz', counts=x,
                        units=people.unit.to_numpy(str), starts=lo, ends=hi, shift=shift)
    return x


def runx_tracks():
    """Display identical smoothing in all cohorts. Tests use unsmoothed counts."""
    a = read('combined_counts').query(
        'locus=="RUNX1" and endpoint=="Locus" and mark=="Modified" and eligible')
    s = a[a.study == STUDY]
    assert s.unit.nunique() == len(s) == 12
    edges = 33_600_000 + 20_000 * np.arange(141)
    frames = []
    for row in s.itertuples():
        n, m, h = np.diff(summarize_local(row.profile, coords(21, edges)), axis=0).T
        frames.append(pd.DataFrame(dict(study=STUDY, unit=row.unit, start=edges[:-1],
                      arm='Controls' if row.group == 'Control' else 'Leukemia', total=n, m=m, h=h)))
    b = read('example_profiles').query('locus=="RUNX1"')
    frames.append(b[['unit','start','arm','total','m','h']].assign(study=PUBLIC))
    d = pd.concat(frames, ignore_index=True).sort_values(['study','unit','start'])
    d['end'] = d.start + 20_000
    assert (d.groupby('unit').size() == 140).all()
    rolls = d.groupby('unit')[['total','m','h']].transform(lambda x: x.rolling(5, center=True).sum())
    d['centered_100kb_calls'] = rolls.total
    d['modified_pct'] = 100 * (rolls.m+rolls.h) / rolls.total.where(rolls.total >= 10)
    save(d, 'runx_counts')
    curves = d.groupby(['study','arm','start','end'], as_index=False).agg(
        n=('modified_pct','count'), modified=('modified_pct','mean'))
    curves.loc[curves.n < 4, 'modified'] = np.nan
    save(curves, 'runx_tracks')


def paired_sites():
    """Keep whole-domain subtype tests separate from descriptive edge means."""
    people, dom = read('blood_profiles'), read('blood_domains')
    z = np.load(WORK/'blood_domains.npz')
    assert np.array_equal(z['units'], people.unit) and np.array_equal(z['regions'], dom.hg19)
    pub = people.study == PUBLIC
    a = read('combined_counts').query(
        'locus=="RUNX1" and endpoint=="Locus" and mark=="Modified" and eligible').copy()
    a = a[a.study.isin([STUDY, PUBLIC])]
    a['arm'] = np.where(a.group == 'Control', 'Controls', 'Leukemia')
    fields = ['locus','mark','unit','study','arm','boundary','interior','difference']
    obs = [a[fields]]
    for row in read('example_tests').query('primary_curve and locus!="RUNX1"').itertuples():
        which, = dom.index[(dom.chr == row.chr) & (dom.start == row.start) & (dom.end == row.end)]
        counts = z['counts'][:,1:,which,:]
        keep = pub & (counts[...,0].min(1) >= 20)
        col = 1 if row.mark == '5mC' else 2
        left, right = (100 * counts[keep,:,col] / counts[keep,:,0]).T
        vals = people.loc[keep,['unit','study','subtype']].rename(columns={'subtype':'arm'})
        obs.append(vals.assign(locus=row.locus, mark=row.mark, boundary=left, interior=right,
                               difference=left-right)[fields])
    pairs = pd.concat(obs, ignore_index=True)
    save(pairs, 'locus_pairs')
    summary = pairs.groupby(['locus','mark','study','arm'], as_index=False).agg(
        n=('unit','size'), boundary=('boundary','mean'), interior=('interior','mean'),
        difference=('difference','mean'))
    save(summary, 'locus_edges')

    # A case-control test measures a difference in paired contrasts. It is
    # distinct from testing whether a single group's mean is zero.
    genome = read('boundary_replication').query('method=="Pooled"')
    comparisons = []
    for gene, source, contrast in [('RUNX1',STUDY,'Leukemia vs controls'),
                                    ('CTCF genome-wide',STUDY,'Leukemia vs controls'),
                                    ('CTCF genome-wide',STUDY,'ALL vs AML'),
                                    ('CTCF genome-wide',PUBLIC,'ALL vs AML')]:
        v = a if gene == 'RUNX1' else genome
        v = v[(v.study == source) & (v.group != 'MPAL')].copy()
        if contrast == 'ALL vs AML':
            v = v[v.group != 'Control'].copy()
            v['subtype'] = v.group.replace({'B-ALL':'ALL','ETP-ALL':'ALL'})
            g = v.subtype.eq('ALL').to_numpy()
        else:
            g = v.group.ne('Control').to_numpy()
        u = v.difference.to_numpy()
        est, p = public_effect(u,v) if source == PUBLIC else permute(u,g)
        comparisons.append(dict(region=gene, study=source, contrast=contrast, n1=g.sum(),
                                n2=(~g).sum(), first=u[g].mean(), second=u[~g].mean(),
                                delta=est, p=p, adjusted_for_tissue=source == PUBLIC))
    tests = pd.DataFrame(comparisons)
    tests['holm_p'] = holm(tests.p.to_numpy())
    save(tests, 'edge_contrasts')
    print(summary.to_string(index=False))
    print(tests.to_string(index=False))


def projection(perc, meta, public):
    """Project each centered regional profile on the public ALL–AML contrast."""
    x = perc - perc.mean(1, keepdims=True)
    is_all = meta.subtype.to_numpy() == 'ALL'
    # Fit specimen-adjusted contrasts on the public samples exclusively.
    coef, _ = public_effect(x[public], meta.loc[public])
    midpoint = (x[public & is_all].mean(0) + x[public & ~is_all].mean(0)) / 2
    v = x - midpoint
    return v @ coef / (np.linalg.norm(v, axis=1) * np.linalg.norm(coef))


def blocked_labels(meta):
    """Preserve the ALL count within each specimen stratum, including mixed samples."""
    from itertools import combinations, product
    from math import comb, prod

    labels = meta.subtype.eq('ALL').to_numpy()
    strata = [np.flatnonzero(meta.tissue.to_numpy() == t) for t in sorted(meta.tissue.unique())]
    size = prod(comb(len(ix), int(labels[ix].sum())) for ix in strata)
    if size <= 20000:
        sets = [list(combinations(ix, labels[ix].sum())) for ix in strata]
        assignments = np.zeros((size, len(labels)))
        for i, parts in enumerate(product(*sets)):
            for part in parts:
                assignments[i, list(part)] = 1
    else:
        rng = np.random.default_rng(131226)
        assignments = np.zeros((20000, len(labels)))
        for ix in strata:
            order = rng.random((19999, len(ix))).argsort(1)
            assignments[1:, ix] = labels[ix][order]
        assignments[0] = labels
    # With fixed stratum margins the residualized label has constant norm.
    proportions = np.empty(len(labels))
    for ix in strata:
        proportions[ix] = labels[ix].mean()
    w = assignments - proportions
    v = labels - proportions
    return v, w, size <= 20000


def blocked_test(kernel, meta, *, distribution=False):
    v, w, exact = blocked_labels(meta)
    obs = v @ kernel @ v
    null = np.sum((w @ kernel) * w, axis=1)
    if distribution:
        return null / (v @ v) / kernel.trace()
    return dict(assignments=len(null), exact=exact,
                R2=obs / (v @ v) / kernel.trace(), p=np.mean(null >= obs - 1e-11))


def global_test(z, domains, meta, eligible):
    """Omnibus tests across entire profiles, independent of the transfer analysis."""
    tests, axes = [], []
    for study in (PUBLIC, STUDY):
        ix = meta.study.eq(study).to_numpy()
        info = meta[ix].reset_index(drop=True)
        for k, position in enumerate(['Domain', 'Shifted']):
            kernels = []
            for source, group in (SETS[0], SETS[3], SETS[4]):
                keep = eligible & (domains.series.eq(source) & domains.group.eq(group)).to_numpy()
                c = z[ix,k][:,keep]
                for mark in (1, 2):
                    x = c[...,mark] / c[...,0]
                    x -= x.mean(1, keepdims=True)
                    x -= x.mean(0, keepdims=True)
                    kernel = x @ x.T
                    kernels.append(kernel / kernel.trace())
            all_marks = np.mean(kernels, axis=0)
            tests.append(dict(study=study, position=position, **blocked_test(all_marks, info)))
            vals, vecs = np.linalg.eigh(all_marks)
            if position == 'Domain':
                for j in (1,2):
                    info[f'PC{j}'] = vecs[:,-j] * np.sqrt(vals[-j])
                    info[f'PC{j}_pct'] = vals[-j] * 100 / all_marks.trace()
                axes.append(info)
    d = pd.DataFrame(tests)
    d['holm_p'] = holm(d.p.to_numpy())
    save(d, 'remap_global')
    save(pd.concat(axes,ignore_index=True), 'remap_axes')
    print(d.to_string(index=False))


def transfer(counts, domains, people):
    """Use all jointly covered domains, with no outcome-based feature selection."""
    cases = people.subtype.ne('Control').to_numpy()
    z = counts[cases]
    meta = people[cases].reset_index(drop=True)
    pub = meta.study.eq(PUBLIC).to_numpy()
    group = meta.loc[~pub,'subtype'].eq('ALL').to_numpy()
    assert (sum(pub), sum(group), sum(~group)) == (37, 6, 3)
    scores, tests = [], []
    # Use matched windows for the placement check. No threshold is fitted.
    eligible = z[...,0].min(axis=(0,1)) >= 50
    global_test(z, domains, meta, eligible)
    save(domains.assign(minimum=z[...,0].min(axis=(0,1)), retained=eligible), 'remap_coverage')
    for channel, position in enumerate(['Domain', 'Shifted']):
        panel = []
        for study, label in SETS:
            groupmask = (domains.series.eq(study) & domains.group.eq(label)).to_numpy()
            take = eligible & groupmask
            c = z[:,channel,take]
            assert c.shape[1] > 0
            views = [projection(100 * c[...,j] / c[...,0], meta, pub) for j in (1, 2)]
            panel.append(np.array(views))
        # Average within marks, then across marks. Do not stack people across maps.
        main = np.mean(np.array(panel)[[0,3,4]], axis=0)
        for (source, label), values in zip([('Three maps','B-ALL, T-ALL, AML')] + SETS,
                                            [main] + panel):
            for mark, vec in zip(['Both','5mC','5hmC'], [values.mean(0),*values]):
                v = vec[~pub]
                key = dict(series=source, group=label, position=position, mark=mark)
                scores.append(meta.loc[~pub,['unit','tissue','subtype']].assign(score=v, **key))
                delta, p = permute(v,group)
                tests.append(dict(**key, ALL_n=group.sum(), AML_n=(~group).sum(),
                                  ALL_mean=v[group].mean(), AML_mean=v[~group].mean(),
                                  delta=delta, p=p))
    results = pd.DataFrame(tests)
    previous = read('blood_score_tests')
    pooled = np.r_[previous.p.to_numpy(),results.p.to_numpy()]
    results['holm_all'] = holm(pooled)[len(previous):]
    results['family_n'] = len(pooled)
    save(pd.concat(scores,ignore_index=True), 'remap_scores')
    save(results, 'remap_transfer')
    print(results[results.mark=='Both'].to_string(index=False))


def from_cache(domains, people):
    with np.load(WORK/'remap_counts.npz') as z:
        assert np.array_equal(z['units'],people.unit)
        assert np.array_equal(z['starts'],coords(domains.chr,domains.start))
        assert np.array_equal(z['ends'],coords(domains.chr,domains.end))
        return z['counts']


if __name__ == '__main__':
    runx_tracks()
    paired_sites()
    domains, people = read('remap_domains'), read('blood_profiles')
    transfer(collect(domains, people), domains, people)
