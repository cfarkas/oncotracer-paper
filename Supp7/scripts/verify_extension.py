"""Independent numerical checks for the external evidence and plotted sample denominators."""
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon
from study_paths import OUT8


def read(key):
    return pd.read_table(OUT8/(key+'.tsv'))


def assert_holm(t):
    tab=t.sort_values('p')
    ps=tab.p.to_numpy()
    adjusted=np.maximum.accumulate(ps*np.arange(len(t),0,-1)).clip(max=1)
    np.testing.assert_allclose(adjusted,tab.holm_p,rtol=1e-7)


def verify_extension():
    primary=read('by_person')
    recon=read('combined_units')
    for key,name in [('GM12878 20 kb','RUNX1'),('Cortex 20 kb','PDGFRA')]:
        a=primary[(primary.design==key)&(primary.method=='Pooled')].dropna()
        for mark in ('5mC','5hmC'):
            x=a[a.mark==mark].set_index('donor').difference.sort_index()
            b=recon[(recon.locus==name)&(recon.study=='This Study')&(recon.mark==mark)&(recon.endpoint=='Genome')]
            y=b.set_index('unit').difference.sort_index()
            pd.testing.assert_series_equal(x,y,check_names=False)
    tests=read('extension_tests')
    for row in tests.itertuples():
        a=recon[(recon.locus==row.locus)&(recon.endpoint==row.endpoint)&(recon.mark==row.mark)]
        if row.source=='Combined':
            a=a[~a.group.isin(['Older adults','Control'])]
        elif row.source=='Controls':a=a[a.group=='Control']
        else:a=a[(a.study==row.source)&a.group.ne('Control')]
        assert len(a)==row.n and a.unit.is_unique
        np.testing.assert_allclose((a.boundary-a.interior).mean(),row.difference,atol=1e-7)
        assert not (a.tissue=='Pericardial fluid').any()
        if row.n>=3:
            x=a.difference.to_numpy()
            np.testing.assert_allclose(binomtest(int((x<0).sum()),int((x!=0).sum())).pvalue,row.p,rtol=1e-8)
    for _,q in tests.dropna(subset=['p']).groupby('endpoint'):
        assert_holm(q)
    sens=read('sensitivity_tests')
    for _,q in sens.groupby('family'):assert_holm(q)
    for r in sens.itertuples():
        x=primary[(primary.design==r.design)&(primary.method==r.method)&(primary.mark==r.mark)].difference.dropna()
        assert len(x)==r.n
        if not x.abs().duplicated().any() and not (x==0).any():
            np.testing.assert_allclose(wilcoxon(x,method='exact').pvalue,r.p)
    raw=read('combined_counts')
    assert not raw[(raw.study.isin(['GSE280038','GSE289246','GSE304784']))&raw.mark.ne('Modified')].shape[0]
    assert len(read('public_inputs'))==213
    assert len(read('public_contacts'))==16
    assert len(read('contact_distances'))==80
    # Permute map identities again on the 55 saved similarities, never the pairs.
    pairs=read('tad_pairs')
    cohort=read('tad_cohort')
    info=read('tad_tests')
    for row in info.itertuples():
        v=pairs[pairs.tolerance_kb==row.tolerance_kb]
        assert len(v)==55
        def delta(codes):
            count=v['first'].isin(codes).astype(int)+v['second'].isin(codes).astype(int)
            w=v.groupby(count).agreement.mean()
            return .5*(w[0]+w[2])-w[1]
        truth=delta(cohort[cohort.group=='Healthy']['sample'])
        null=np.array([delta(t)for t in combinations(cohort['sample'],3)])
        assert len(null)==165
        np.testing.assert_allclose(row.separation,truth)
        np.testing.assert_allclose(row.p,(abs(null)>=abs(truth)-1e-8).mean())
    assert_holm(info)
    assert len(read('tad_subsampling'))==100
    print('Verified 213 external profiles, 16 local contact maps, all whole-map permutations and adjusted P values.')


if __name__=='__main__':
    verify_extension()
