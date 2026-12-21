"""Test whether ALL and AML differ at domain edges, in interiors, or in the gap.

The unit of inference is one profile. For the interaction, subtract the two
locations within each profile *before* shuffling diagnoses. Keep the paired
measurements together. External contact maps are fixed annotations.
"""
import numpy as np
import pandas as pd
from scipy.stats import binomtest

from boundaries import match
from domain_methylation import blocked_labels
from examples import read
from features import FIG, OUT8, WORK, coords, domain_map, inside, nearest
from measure import holm

RESULTS = FIG / 'position_results'
LOCAL, PUBLIC = 'This Study', 'GSE280090'
MARKS = ['5mC', '5hmC', 'Modified']
POSITIONS = ['boundary', 'interior', 'boundary_minus_interior']


def write(df, name):
    df.to_csv(RESULTS / (name + '.tsv'), index=False, sep='\t',
              float_format='%.10g', na_rep='NA')


def adjust(df):
    """One multiplicity family for every row passed to this function."""
    p = df.p.to_numpy()
    assert np.isfinite(p).all()
    order = p.argsort()[::-1]
    q = np.zeros_like(p)
    q[order] = np.minimum.accumulate(p[order]*len(p)/np.arange(len(p), 0, -1))
    return df.assign(q_BH=q, p_Holm=holm(p))


def exact_tail(meta, values, raw):
    """Count tail assignments without materializing the Cartesian product.

    The largest block has C(26, 7) assignments. Sort its sums once, then
    binary-search both tails for each sum across the remaining blocks.
    """
    from itertools import combinations
    from math import comb, prod

    blocks = (meta.study + ' | ' + meta.tissue).to_numpy()
    labels = meta.subtype.eq('ALL').to_numpy()
    parts = []
    for b in np.unique(blocks):
        group = np.flatnonzero(blocks == b)
        k = int(labels[group].sum())
        if k == 0 or k == len(group):
            continue
        z = values[group] - values[group].mean(axis=0)
        if k > len(group)-k:
            k, z = len(group)-k, -z
        size = comb(len(group), k)
        indices = np.fromiter(combinations(range(len(group)), k),
                              dtype=np.dtype(('i4',(k,))), count=size)
        parts.append((size, indices, z))
    parts.sort(key=lambda t: t[0], reverse=True)
    total = prod(t[0] for t in parts)
    probs = []
    for j, obs in enumerate(raw):
        sums = [z[:, j][ind].sum(axis=1) for _, ind, z in parts]
        large = np.sort(sums[0])
        offsets = np.zeros(1)
        for arr in sums[1:]:
            offsets = np.add.outer(offsets, arr).ravel()
        cutoff = max(0, abs(obs)-1e-9)
        hits = np.searchsorted(large, -cutoff-offsets, side='right')
        hits += len(large) - np.searchsorted(large, cutoff-offsets, side='left')
        probs.append(hits.sum()/total if cutoff else 1.)
    return np.array(probs), total


def precise_tail(meta, values, raw):
    """Resolve small tails in the global screen with 999,999 random assignments."""
    labels = meta.subtype.eq('ALL').to_numpy()
    blocks = (meta.study + ' | ' + meta.tissue).to_numpy()
    ix = [np.flatnonzero(blocks == b) for b in np.unique(blocks)]
    # Centering within blocks gives the same numerator as residualizing the label.
    z = values.copy()
    for group in ix:
        z[group] -= z[group].mean(0)
    assert np.allclose(labels @ z, raw)
    rng = np.random.default_rng(181226)
    hits = np.ones(len(raw), dtype=int)
    for offset in range(1, 1_000_000, 10000):
        n = min(10000, 1_000_000-offset)
        assignments = np.zeros((n, len(labels)))
        for group in ix:
            order = rng.random((n,len(group))).argsort(1)
            assignments[:, group] = labels[group][order]
        hits += (np.abs(assignments @ z) >= np.abs(raw)-1e-9).sum(axis=0)
    return hits/1_000_000


def test(meta, values, precise=False, enumerate_all=False):
    """Adjusted difference of means and two-sided stratified randomization P."""
    strata = meta.study + ' | ' + meta.tissue
    labels = meta.subtype.eq('ALL')
    active = labels.groupby(strata).transform('nunique').eq(2)
    if not active.any():
        return None
    v, w, exact = blocked_labels(meta.assign(tissue=strata))
    # Pure strata have zero residualized label. They remain visible in figures.
    assert np.allclose(v[~active], 0) and np.isfinite(values).all()
    raw = v @ values
    obs = raw / (v @ v)
    p = np.empty_like(obs)
    for j in range(0, values.shape[1], 128):
        sl = slice(j, j+128)
        p[sl] = (np.abs(w @ values[:, sl]) >= np.abs(raw[sl])-1e-10).mean(0)
    if precise and not exact:
        p = precise_tail(meta, values, raw)
    assignments = np.full(len(p), 1_000_000 if precise and not exact else len(w), dtype='i8')
    exact_flag = np.full(len(p),exact)
    # Enumerate small tails to avoid a Monte Carlo floor in the adjusted P values.
    refine = np.ones(len(p), bool) if enumerate_all else p <= (.0002 if precise else .002)
    if not exact and refine.any():
        p[refine], assignments[refine] = exact_tail(meta, values[:,refine], raw[refine])
        exact_flag[refine] = True
    counts = dict(n_first=labels.sum(), n_second=(~labels).sum(),
                  informative_first=(active & labels).sum(), informative_second=(active & ~labels).sum(),
                  assignments=assignments, exact=exact_flag)
    return pd.DataFrame(dict(delta_pp=obs, p=p, **counts))


def joint_loci():
    """Test both marks at all six previously inspected AML-map intervals."""
    rows = []
    for gene, a in read('example_AML_methylation').groupby('gene'):
        assert len(a) == a.unit.nunique() == 46
        t = test(a, a[['m_pct','h_pct']].to_numpy(), enumerate_all=True)
        rows.append(t.assign(gene=gene, mark=MARKS[:2], chrom=a.chr.iloc[0],
                             start=a.start.iloc[0], end=a.end.iloc[0]))
    write(adjust(pd.concat(rows, ignore_index=True)), 'joint_loci')


def motif_counts(meta, n):
    arrays = []
    for row in meta.itertuples():
        if row.study == LOCAL:
            raw = np.load(WORK/(row.unit+'.npz'))['counts']
            counts = raw[:, 3:10].sum(1, dtype='i8')  # motif midpoint ±100 bp
            counts[:, 0] = counts.sum(1)
        else:
            counts = np.load(WORK/'external'/(row.unit+'.npz'))['counts'][:n]
        assert len(counts) == n and (counts[:,0] >= counts[:,1:].sum(1)).all()
        arrays.append(counts)
    return np.stack(arrays)


def designs(a):
    # Leave the non-blood reference maps out of this leukemia analysis.
    for name, p in read('pairs').groupby('design'):
        if name.startswith(('GM12878', 'Spleen', 'Insulation')) and 'Midpoint' not in name:
            yield name, p, read('designs').set_index('design').at[name,'max_abs_SMD']
    a['log_tss'] = np.log10(1+a.tss_bp)
    z = coords(a.chr, a.mid)
    _, boundaries, ends = domain_map('Insulation')
    index = nearest(z, ends)
    gap = abs(z - ends[index])
    for strength in ('Strong','Weak'):
        group = boundaries.strength.to_numpy()[index] == strength
        for width in (10, 20):
            pairs, qc = match(a, group & (gap <= width*1000), gap >= 100_000)
            yield f'Insulation {strength} {width} kb', pairs, qc.matched.abs().max()
    for (series, group), d in read('remap_domains').groupby(['series','group']):
        d = d.sort_values(['chr','start'])
        ends = np.unique(np.r_[coords(d.chr,d.start), coords(d.chr,d.end)])
        distance = abs(z - ends[nearest(z, ends)])
        core = (distance >= 100_000) & inside(z, d)
        for width in (20, 40):
            pairs, qc = match(a, distance <= width*1000, core)
            yield f'{series} {group} {width} kb', pairs, qc.matched.abs().max()


def percentages(counts, threshold):
    total = counts[..., 0, None]
    return 100*counts[..., 1:] / np.where(total >= threshold, total, np.nan)


def paired_estimates(meta, name, weighting, n, pct, nsites, balance=np.nan):
    # pct axes are profile, position, mark. Never infer unmeasured states as zero.
    out = []
    for j, mark in enumerate(MARKS):
        a, b = (pct[..., j] if j < 2 else pct.sum(axis=-1)).T
        out.append(meta.assign(reference=name, weighting=weighting, candidate_pairs=n,
                               max_abs_SMD=balance, mark=mark, boundary=a, interior=b,
                               boundary_minus_interior=a-b, n_boundary=nsites[:,0],
                               n_interior=nsites[:,1]))
    return pd.concat(out, ignore_index=True)


def influence(meta, x, pairs):
    """Effect sizes, without selecting a new P value for each deletion."""
    case = meta.subtype.ne('Control').to_numpy()
    meta = meta[case].reset_index(drop=True)
    totals = x[case].sum(axis=1)
    records = []
    for source, subset in [('Pooled',meta)] + list(meta.groupby('study')):
        def save_drop(frame, counts, excluded, label):
            blocks = frame.study + ' | ' + frame.tissue
            lab = frame.subtype.eq('ALL').astype(float)
            v = (lab - lab.groupby(blocks).transform('mean')).to_numpy()
            pct = percentages(counts,50)[...,0]
            diff = pct[:,0]-pct[:,1]
            records.append(dict(population=source, exclusion=excluded, label=str(label),
                                delta_pp=v @ diff / (v @ v)))
        i = subset.index
        save_drop(subset, totals[i], 'None', 'All')
        for index in i:
            keep = subset.drop(index=index)
            save_drop(keep, totals[keep.index], 'Profile', meta.at[index,'unit'])
        for chrom in range(1, 23):
            rest = totals - x[case][:, pairs.chr.eq(chrom)].sum(axis=1)
            save_drop(subset, rest[i], 'Chromosome', chrom)
    write(pd.DataFrame(records), 'strong_influence')


def ctcf_profiles(meta):
    atlas = pd.read_table(OUT8/'motifs.tsv.gz')
    atlas = atlas.loc[atlas.eligible].reset_index(drop=True)
    counts = motif_counts(meta, len(atlas))
    for name, pairs, balance in designs(atlas):
        x = counts[:, pairs[['edge','interior']].to_numpy()]
        n = len(pairs)
        totals = x.sum(axis=1)
        pct = percentages(totals, 50)
        if name == 'GM12878 20 kb':
            orig = read('combined_counts').query("endpoint=='Genome' and cohort=='Blood / marrow'")
            for j, mark in enumerate(MARKS[:2]):
                ref = orig.loc[orig.mark.eq(mark)].set_index('profile').loc[meta.unit]
                assert np.allclose(pct[..., j], ref[['boundary','interior']].to_numpy())
        yield paired_estimates(meta, name, 'Calls', n, pct, totals[...,0], balance)
        if name == 'Insulation Strong':
            influence(meta, x, pairs)
        if name in ('GM12878 20 kb','Insulation Strong','Insulation Weak'):
            sites = percentages(x, 1)
            for paired in (False, True):
                ok = x[..., 0] > 0
                if paired:
                    ok &= ok.all(axis=2, keepdims=True)
                num = ok.sum(axis=1)
                mean = np.where(ok[..., None], sites, 0).sum(axis=1)
                mean /= np.where(num >= 20, num, np.nan)[..., None]
                method = 'Covered pairs' if paired else 'Equal sites'
                yield paired_estimates(meta, name, method, n, mean, num)


def contrasts(meta):
    """All stratified estimates use only strata with both labels represented."""
    local = meta.study.eq(LOCAL)
    cases = meta.subtype.ne('Control')
    pb = meta.tissue.isin(['PB','Peripheral blood'])
    bm = meta.tissue.isin(['BM','Bone marrow'])
    for name, where in [('Pooled', cases), (PUBLIC, cases & ~local), (LOCAL, cases & local),
                        ('No ETP-ALL', cases & meta.group.ne('ETP-ALL')),
                        ('Peripheral blood', cases & pb), ('Bone marrow', cases & bm)]:
        yield name, 'ALL - AML', meta.loc[where]
    # Controls were sampled from blood. Do not compare them with marrow.
    for label in ['ALL', 'AML', 'Leukemia']:
        keep = ~cases | meta.subtype.eq(label) if label != 'Leukemia' else pb
        x = meta.loc[local & pb & keep]
        yield 'Local blood', label + ' - Control', x.assign(subtype=np.where(x.subtype.eq('Control'),'Control','ALL'))


def global_tests(estimates):
    stats, summaries, blocks = [], [], {}
    for (name, weight, mark), a in estimates.groupby(['reference','weighting','mark']):
        params = dict(reference=name, weighting=weight, mark=mark)
        a = a.dropna(subset=POSITIONS)
        for source, contrast, group in contrasts(a):
            key = (source, contrast, tuple(group.unit))
            _, matrices, features = blocks.setdefault(key, (group, [], []))
            matrices.append(group[POSITIONS].to_numpy())
            features.extend(dict(**params, population=source, contrast=contrast, endpoint=loc)
                            for loc in POSITIONS)
        for source, subset in [('Pooled',a)] + list(a.groupby('study')):
            for subtype, group in subset.groupby('subtype'):
                if source == 'Pooled' and subtype == 'Control':
                    continue
                diff = group.boundary_minus_interior
                n, lower = (diff != 0).sum(), (diff < 0).sum()
                p = binomtest(lower, n).pvalue if n else 1.
                summaries.append(dict(**params, population=source, subtype=subtype,
                                      n=len(group), lower=lower, ties=len(group)-n,
                                      boundary=group.boundary.mean(), interior=group.interior.mean(),
                                      difference=diff.mean(), p=p))
    # Test whether the subtype gaps themselves differ at strong and weak boundaries.
    # A significant result for one strength alone cannot establish that contrast.
    for mark in MARKS:
        a = estimates[(estimates.mark == mark) & (estimates.weighting == 'Calls')]
        strong = a[a.reference == 'Insulation Strong'].copy()
        weak = a[a.reference == 'Insulation Weak'].set_index('unit').loc[strong.unit]
        strong[POSITIONS] -= weak[POSITIONS].to_numpy()
        for source, contrast, group in contrasts(strong):
            key = (source, contrast, tuple(group.unit))
            _, matrices, features = blocks[key]
            matrices.append(group[POSITIONS].to_numpy())
            features.extend(dict(reference='Strong minus weak', weighting='Calls', mark=mark,
                                 population=source, contrast=contrast, endpoint=loc) for loc in POSITIONS)
    for group, matrices, features in blocks.values():
        t = test(group, np.column_stack(matrices), precise=True)
        if t is not None:
            stats.append(pd.DataFrame(features).join(t))
    write(adjust(pd.concat(stats, ignore_index=True)), 'spatial_tests')
    write(adjust(pd.DataFrame(summaries)), 'within_subtype')


def domain_counts(meta):
    domains = read('blood_domains')
    z = np.load(WORK/'blood_domains.npz')
    assert np.array_equal(meta.unit, z['units']) and np.array_equal(domains.hg19, z['regions'])
    # The two 20-kb ends and the deep interior are disjoint within each interval.
    # Reference intervals can overlap one another, so inference stays at profile level.
    long = (domains.end - domains.start >= 300_000).to_numpy()
    return domains[long].reset_index(drop=True), z['counts'][:,1:,long,:].transpose(0,2,1,3)


def domain_profiles(meta, x):
    # Same list of intervals in both groups. Short domains have little interior.
    name = 'E-MTAB-13122 all CpGs'
    sums = x.sum(axis=1)
    yield paired_estimates(meta, name, 'Calls', x.shape[1], percentages(sums, 50), sums[...,0])
    cases = meta.subtype.ne('Control').to_numpy()
    shared = (x[cases,...,0] >= 5).all(axis=(0,2))
    y = x[cases][:, shared]
    assert shared.sum() > 0
    yield paired_estimates(meta.loc[cases], name, 'Equal domains', shared.sum(),
                           percentages(y, 5).mean(axis=1), np.full((len(y),2), shared.sum()))


def scan(meta, domains, x):
    """Compare positions and the interaction, with identical coverage masks per TAD."""
    rows = []
    pub = meta.study.eq(PUBLIC).to_numpy()
    local = (~pub) & meta.subtype.ne('Control').to_numpy()
    covered = (x[...,0] >= 20).all(axis=2)
    eligible = covered[pub].all(axis=0)
    pooled = eligible & (covered[local].sum(axis=0) >= 5)
    # Group domains with the same available profiles to reuse label permutations.
    for source, profiles, use in [(PUBLIC, pub, eligible), ('Pooled', pub|local, pooled),
                                  (LOCAL, local, pooled)]:
        masks, ids = np.unique(covered[profiles][:,use].T, axis=0, return_inverse=True)
        for k, mask in enumerate(masks):
            ix = np.flatnonzero(use)[ids.ravel() == k]
            who = np.flatnonzero(profiles)[mask]
            y = percentages(x[who][:,ix], 20)
            y = np.concatenate([y, y.sum(axis=3, keepdims=True)], axis=3)
            y = np.concatenate([y, y[:,:,[0]] - y[:,:,[1]]], axis=2)
            t = test(meta.iloc[who], y.reshape(len(who), -1))
            if t is None:
                continue
            grid = pd.MultiIndex.from_product([ix, POSITIONS, MARKS], names=['i','endpoint','mark'])
            frame = grid.to_frame(index=False).join(t)
            rows.append(frame.assign(population=source))
    table = pd.concat(rows, ignore_index=True).join(domains[['chr','start','end','hg19']], on='i')
    # Report the paired raw values behind the illustrated, post hoc TAD.
    # Restrict the choice to the smallest adjusted interaction across the full scan.
    table = adjust(table.drop(columns='i'))
    write(table, 'domain_scan')
    changes = table.query("population=='Pooled' and endpoint=='boundary_minus_interior'")
    top = changes.nsmallest(1,'p').iloc[0]
    idx = domains.index[domains.hg19 == top.hg19].item()
    people = (local|pub) & covered[:, idx]
    example = meta.loc[people].copy()
    for j, region in enumerate(POSITIONS[:2]):
        data = x[people,idx,j]
        for k, name in enumerate(['calls','m','h']):
            example[f'{region}_{name}'] = data[:,k]
        for k, mark in enumerate(MARKS[:2]):
            example[f'{region}_{mark}'] = percentages(data,20)[:,k]
    for mark in MARKS[:2]:
        example[f'gap_{mark}'] = example[f'boundary_{mark}'] - example[f'interior_{mark}']
    write(example.assign(chrom=top.chr, start=top.start, end=top.end), 'example_profiles')
    genes = read('blood_genes')
    positions = genes[(genes.chrom == top.chr) & (genes.pos >= top.start) & (genes.pos < top.end)]
    write(positions[['chrom','pos','strand','gene']].drop_duplicates(), 'example_genes')


if __name__ == '__main__':
    RESULTS.mkdir(exist_ok=True)
    meta = read('blood_profiles')
    assert meta.unit.is_unique and meta.subtype.value_counts().to_dict() == {'ALL':18,'AML':28,'Control':7}
    joint_loci()
    domains, x = domain_counts(meta)
    estimates = pd.concat([*ctcf_profiles(meta), *domain_profiles(meta,x)], ignore_index=True)
    write(estimates, 'spatial_profiles')
    global_tests(estimates)
    scan(meta, domains, x)
