"""Joint, label-blind ordination and descriptive summaries for illustrated genes."""
import numpy as np
import pandas as pd

from blood_counts import BIN, save
from domain_maps import MTAB, RESULT, SETS
from domain_methylation import blocked_labels, blocked_test, from_cache
from examples import read
from measure import holm


def pooled_kernel(counts, domains, meta, balance):
    """All cases enter one coordinate system. Give each map and mark equal weight."""
    kernels = []
    n = 0
    for series, group in [SETS[0], SETS[3], SETS[4]]:
        keep = domains.retained & domains.series.eq(series) & domains.group.eq(group)
        n += keep.sum()
        region = counts[:, keep.to_numpy()]
        for mark in (1, 2):
            x = region[..., mark] / region[..., 0]
            x -= x.mean(1, keepdims=True)
            # Remove the study mean of each feature without using diagnosis.
            for indices in meta.groupby('study').indices.values():
                x[indices] -= x[indices].mean(0)
                # Otherwise noisier, shallower libraries dominate the joint axes.
                if balance:
                    x[indices] /= np.sqrt(np.mean(x[indices]**2))
            kernel = x @ x.T
            kernels.append(kernel / kernel.trace())
    return np.mean(kernels, axis=0), n


def combined(z, domains, meta):
    block = meta.assign(tissue=meta.study + ' / ' + meta.tissue)
    tests = []
    for k, placement in enumerate(['Domain','Shifted']):
        for balance in (False, True):
            kernel, n = pooled_kernel(z[:, k], domains, meta, balance)
            tests.append(dict(position=placement, scaled=balance, profiles=len(meta),
                              intervals=n, **blocked_test(kernel, block)))
        if placement == 'Domain':
            vals, vectors = np.linalg.eigh(kernel)
            scores = meta.copy()
            for pc in (1, 2):
                v = vectors[:, -pc]
                # Fix axis orientation independent of the order of diagnosis labels.
                v *= np.sign(v[np.abs(v).argmax()])
                scores[f'PC{pc}'] = v * np.sqrt(vals[-pc])
                scores[f'PC{pc}_pct'] = 100 * vals[-pc] / kernel.trace()
            save(scores, 'pooled_axes')
    table = pd.DataFrame(tests)
    table['holm_p'] = holm(table.p.to_numpy())
    save(table, 'pooled_tests')
    print(table.to_string(index=False))


def contacts(region):
    """Five independent AML maps in hg19. Use complete 50-kb pixels only."""
    left = region.left_hg19 - 6 * BIN
    right = region.right_hg19 + 6 * BIN
    start = np.arange(left, right, BIN)
    i, j = np.triu_indices(len(start), 2)
    gap = j - i
    maps = read('remap_cohorts')
    maps = maps[(maps.series == MTAB) & (maps.group == 'AML')]
    profiles = []
    for profile in maps.profile:
        with np.load(RESULT / (profile+'.npz')) as data:
            a = data[str(region.chr)]
        # Use the same bin coverage filter and pseudocount as the insulation caller.
        coverage = a[:,2:20].sum(1).astype(float)
        for d in range(2,20):
            coverage[d:] += a[:-d,d]
        good = coverage >= max(1, .2*np.median(coverage[coverage>0]))
        assert good[start//BIN].all() and gap.max() < a.shape[1]
        expected = np.zeros(a.shape[1])
        for d in np.unique(gap):
            expected[d] = a[:-d,d][good[:-d] & good[d:]].mean()
        profiles.append(np.log2((a[start[i]//BIN,gap]+.5) / (expected[gap]+.5)))
    assert len(profiles)==5
    save(pd.DataFrame(dict(chr=region.chr, bin1_hg19=start[i], bin2_hg19=start[j],
                           median_log2_OE=np.median(profiles,axis=0), maps=len(profiles))),
         'example_AML_contacts')


def illustration(z, domains, meta):
    # EBF1 is an illustrative, post hoc choice. Keep all six inspected loci.
    genes = read('blood_genes')
    rows = []
    for name in ['RUNX1','PAX5','EBF1','ETS1','KIT','SPI1']:
        gene, = genes.query("locus==@name and gene==@name").itertuples()
        i, = domains.index[domains.series.eq(MTAB) & domains.group.eq('AML')
                           & domains.chr.eq(gene.chrom) & domains.start.le(gene.pos)
                           & domains.end.gt(gene.pos)]
        r = domains.iloc[i]
        assert r.retained
        if name == 'EBF1':
            contacts(r)
        total, m, h = z[:, 0, i].T
        rows.append(meta.assign(gene=name, tss=gene.pos, chr=r.chr, start=r.start, end=r.end,
                                left_hg19=r.left_hg19, right_hg19=r.right_hg19,
                                calls=total, m=m, h=h, m_pct=100*m/total, h_pct=100*h/total))
    save(pd.concat(rows,ignore_index=True),'example_AML_methylation')


def example_tests():
    """Condition on specimen type. Test all inspected domains and both marks."""
    results = []
    examples = read('example_AML_methylation')
    for (study, gene), d in examples.groupby(['study','gene']):
        # Use one row per person or accession, irrespective of read depth.
        assert d.unit.is_unique and d.calls.gt(0).all()
        v, w, exact = blocked_labels(d)
        for name, col in [('5mC','m'), ('5hmC','h')]:
            pct = (100*d[col]/d.calls).to_numpy()
            diff = v @ pct / (v @ v)
            null = w @ pct / (v @ v)
            p = (np.abs(null) >= abs(diff)-1e-10).mean()
            results.append(dict(study=study, gene=gene, mark=name,
                                n_ALL=d.subtype.eq("ALL").sum(), n_AML=d.subtype.eq("AML").sum(),
                                adjusted_ALL_minus_AML_pp=diff, assignments=len(w), exact=exact, p=p))
    tests = pd.DataFrame(results)
    assert len(tests) == 24
    tests["holm_p"] = holm(tests.p.to_numpy())
    save(tests,'example_AML_tests')
    return tests


def permutation_histograms(z, domains, meta):
    """Show the null distribution behind the two existing scaled tests."""
    block = meta.assign(tissue=meta.study+' / '+meta.tissue)
    results = read('pooled_tests').query('scaled').set_index('position')
    tables = []
    for i, position in enumerate(['Domain','Shifted']):
        kernel, n = pooled_kernel(z[:,i],domains,meta,True)
        all_r2 = blocked_test(kernel,block,distribution=True)
        ref = results.loc[position]
        assert n == ref.intervals and len(all_r2) == ref.assignments and not ref.exact
        # First row is observed. All other assignments are label shuffles.
        np.testing.assert_allclose(all_r2[0], ref.R2)
        np.testing.assert_allclose((all_r2>=all_r2[0]-1e-11).mean(), ref.p)
        edges = np.arange(0, .1001, .001)
        heights, _ = np.histogram(all_r2[1:], bins=edges)
        assert heights.sum()==len(all_r2)-1
        tables.append(pd.DataFrame(dict(position=position, lower_R2=edges[:-1],
                                        upper_R2=edges[1:],shuffles=heights)))
    save(pd.concat(tables,ignore_index=True),'pooled_null')


if __name__=='__main__':
    domains = read('remap_coverage')
    people = read('blood_profiles')
    cases = people.subtype.isin(['ALL','AML'])
    z = from_cache(domains,people)[cases.to_numpy()]
    info = people[cases].reset_index(drop=True)
    combined(z, domains, info)
    illustration(z, domains, info)
    example_tests()
    permutation_histograms(z, domains, info)
