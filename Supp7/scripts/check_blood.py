"""Recompute selected values from independent inputs, including the published Hi-C axes."""
import itertools
import json

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import pdist, squareform

from blood_counts import FILES, MAPS, PUBLIC, STUDY, OUT8, WORK, sources
from public_inputs import CACHE
from features import coords


def read(name):
    return pd.read_table(OUT8/(name+'.tsv'))


def contacts():
    df = read('blood_contacts')
    for gene,(chrom,lo) in MAPS.items():
        d = df[df.locus==gene]
        path = FILES/(gene+'.json') if gene!='RUNX1' else FILES.parent/'gm1.json'
        a = np.asarray(json.loads(path.read_text())['data'])
        ix = (d.bin1.to_numpy()-lo)//25_000
        iy = (d.bin2.to_numpy()-lo)//25_000
        assert len(d)==1540 and (d.chr==chrom).all()
        assert np.array_equal(d.observed,sum(a[ix+i,iy+j] for i,j in itertools.product((0,1),repeat=2)))
    # Distances reproduce the all-axis centroid statistic without fitting a model.
    a = read('HiC_axes')
    x = a.filter(regex='^PC').to_numpy()
    dis = squareform(pdist(x, 'sqeuclidean'))
    def within(ix):
        return dis[np.ix_(ix,ix)].sum()/(2*len(ix))
    def r2(ix):
        other = np.setdiff1d(np.arange(9),ix)
        return 1-(within(ix)+within(other))/within(np.arange(9))
    obs = r2(np.flatnonzero(a.subtype=='T-ALL'))
    null = np.array([r2(c) for c in itertools.combinations(range(9),4)])
    result = read('HiC_subtypes').iloc[0]
    assert np.isclose(obs,result.R2) and np.isclose(np.mean(null>=obs-1e-8),result.p)
    assert len(null)==126 and read('HiC_affected').value.sum()==4519
    return len(df)


def signals():
    t = read('blood_tracks')
    assert t.groupby('unit').size().eq(280).all() and t.unit.nunique()==53
    assert (t.m+t.h<=t.total).all()
    # The first implementation counted RUNX1 calls by fixed-width bin directly.
    d = t[(t.locus=='RUNX1') & (t.study==STUDY)].copy()
    d['mid'] = d.start+25_000
    old = read('locus_libraries').query("locus=='RUNX1'").rename(columns={'sample':'unit'})
    order = ['unit','mid']
    np.testing.assert_array_equal(d.sort_values(order)[['total','m','h']],
                                  old.sort_values(order)[['total','m','h']])
    a = read('blood_bin_tests')
    eligible = a.p.notna()
    np.testing.assert_allclose(stats.false_discovery_control(a.loc[eligible,'p']),a.loc[eligible,'q'])
    lower = a[(a.subset=='Blood and marrow') & (a.mark=='5mC') & (a.delta<=-5)]
    displayed = read('blood_losses')
    assert set(zip(lower.locus,lower.start)) == {
        (row.locus,i) for row in displayed.itertuples() for i in range(row.start,row.end,50_000)}
    assert displayed.bins.sum()==len(lower)
    # Check observed means and exact P values in the strongest bin at each locus.
    for _,g in lower.groupby('locus'):
        row = g.loc[g.delta.idxmin()]
        y = t[(t.study==STUDY)&(t.locus==row.locus)&(t.start==row.start)&(t.total>=10)]
        value = y.m.to_numpy()*100/y.total.to_numpy()
        n = int(row.cases)
        labels = np.array(list(itertools.combinations(range(len(y)),n)))
        first = value[labels].sum(1)
        diff = first/n-(value.sum()-first)/row.controls
        observed = value[y.subtype!='Control'].mean()-value[y.subtype=='Control'].mean()
        assert np.isclose(row.delta,observed)
        assert np.isclose(row.p,np.mean(abs(diff)>=abs(observed)-1e-9))
    return int(eligible.sum()),int(len(lower))


def modules():
    domain = read('blood_domains')
    count = np.load(WORK/'blood_domains.npz')
    m = read('blood_profiles')
    cases = m[(m.study==STUDY)&(m.subtype!='Control')]
    assert cases.subtype.value_counts().to_dict()=={'ALL':6,'AML':3}
    assert m[m.study==PUBLIC].group.value_counts().to_dict()=={'AML':25,'B-ALL':11,'ETP-ALL':1}
    # Site-by-site sums in a public profile verify the interval prefix sums.
    idx = m[m.study==PUBLIC].index[0]
    code = m.loc[idx,'unit']
    g = np.load(CACHE/'coordinate_grid.npy',mmap_mode='r')
    z = coords(g[:,0],g[:,1])
    v = np.memmap(CACHE/(code+'.counts'),mode='r',dtype='<u2').reshape(-1,3)
    for i in range(0,len(domain),17):
        r = domain.iloc[i]
        a,b = np.searchsorted(z,coords(r.chr,[r.start,r.end]))
        np.testing.assert_array_equal(v[a:b].sum(0),count['counts'][idx,0,i])
    d = read('blood_subtypes')
    assert not d.duplicated(['mark','hg19']).any()
    for study in ['external','study']:
        np.testing.assert_allclose(stats.false_discovery_control(d[study+'_p']),d[study+'_q'],atol=1e-8)
    s = read('blood_score_tests')
    assert len(s)==8
    u = s.sort_values('p')
    np.testing.assert_allclose(u.holm,np.minimum(1,np.maximum.accumulate(u.p.to_numpy()*np.arange(8,0,-1))))
    h = read('blood_tad_heatmap')
    for mark,sub in h.groupby('mark'):
        assert sub.groupby('hg19').size().eq(46).all()
        assert np.max(np.abs(sub.groupby(['study','hg19']).z.mean()))<1e-7
        f = d[(d.mark==mark)&(d.external_q<.05)].set_index('hg19')
        a = sub[sub.study==STUDY].pivot(index='unit',columns='hg19',values='centered')
        mat = a.loc[cases.unit,f.index].to_numpy()
        test = s[(s.mark==mark)&s.agree.notna()].iloc[0]
        def matches(g):
            delta = mat[g].mean(0)-mat[~g].mean(0)
            return np.sum(delta*f.external_delta.to_numpy()>0)
        wins = matches((cases.subtype=='ALL').to_numpy())
        null = np.array([matches(~np.isin(np.arange(9),ix)) for ix in itertools.combinations(range(9),3)])
        assert len(null)==84 and wins==test.agree and len(f)==test.domains
        assert np.isclose(test.p,np.mean(null>=wins))
    return len(d)//2


def verify_display():
    # Map estimates come from complete domains. Plot bins never enter the
    # significance screen. Directly recover the 40-kb RUNX1 value for all cases.
    a = read('example_profiles')
    e = read('example_tests')
    assert e.primary_curve.sum()==5 and (e.adjusted_p<.05).all() and (e.display_q<.05).all()
    fdr=read('regional_fdr').dropna(subset=['p']).sort_values('p')
    assert len(fdr)==21
    bh=fdr.p.to_numpy()*len(fdr)/np.arange(1,len(fdr)+1)
    np.testing.assert_allclose(fdr.q,np.minimum(1,np.minimum.accumulate(bh[::-1])[::-1]))
    ref=fdr.query("locus=='RUNX1' and source=='GSE280090' and mark=='Modified'").iloc[0]
    assert np.isclose(ref.q,e.loc[e.locus=='RUNX1','display_q'].item())
    assert np.isclose(ref.holm_p,e.loc[e.locus=='RUNX1','adjusted_p'].item())
    assert (a.end-a.start).eq(20_000).all() and a.groupby(['locus','unit']).size().eq(140).all()
    d = a[(a.locus=='RUNX1') & (a.start>=34_620_000) & (a.end<=34_660_000)]
    total = d.groupby('unit')[['total','m','h']].sum()
    orig = read('combined_units').query("endpoint=='Locus' and study=='GSE280090' and mark=='Modified'")
    assert len(total)==len(orig)==38
    np.testing.assert_allclose(100*(total.m+total.h)/total.total,orig.set_index('unit').loc[total.index].boundary)
    dom = read('blood_subtypes')
    for v in e.query("locus!='RUNX1'").itertuples():
        g = dom[(dom.chr==v.chr)&(dom.start==v.start)&(dom.end==v.end)&(dom.mark==v.mark)]
        assert len(g)==1 and np.isclose(g.external_q.item(),v.adjusted_p) and np.isclose(v.adjusted_p,v.display_q)
        assert np.isclose(g.external_delta.item(),v.estimate)
    scores=read('boundary_replication')
    tests=read('boundary_checks')
    assert len(tests)==6 and tests.holm_p.lt(.05).all()
    for v in tests.itertuples():
        y=scores[(scores.study==v.study)&(scores.method==v.method)].dropna(subset=['difference'])
        assert len(y)==v.n and (y.boundary<y.interior).sum()==v.lower
        np.testing.assert_allclose((y.boundary-y.interior).mean(),v.difference)
        omitted=[y.difference.drop(i).mean() for i in y.index]
        np.testing.assert_allclose([min(omitted),max(omitted)],[v.omit_min,v.omit_max])
        if v.study==PUBLIC:
            assert np.isclose(v.p,stats.binomtest(v.lower,v.n).pvalue,atol=1e-15)
    # Verify the per-site percentages using direct, independent extraction
    # from the original public count files for one case of each disease.
    ref=pd.read_table(OUT8/'motifs.tsv.gz')
    ref=ref[ref.eligible].reset_index(drop=True)
    px=read('pairs').query("design=='GM12878 20 kb'")[['edge','interior']].to_numpy()
    center=coords(ref.chr,ref.mid)[px]
    grid=np.load(CACHE/'coordinate_grid.npy',mmap_mode='r')
    z=coords(grid[:,0],grid[:,1])
    left,right=np.searchsorted(z,center-100),np.searchsorted(z,center+100)
    for typ in ('B-ALL','AML'):
        code=scores[scores.group.eq(typ)&scores.study.eq(PUBLIC)].unit.iloc[0]
        counts=np.memmap(CACHE/(code+'.counts'),mode='r',dtype='<u2').reshape(-1,3)
        vals=[]
        for mark in [0,1]:
            prefix=np.r_[0,counts[:,mark].cumsum(dtype='i8')]
            vals.append(prefix[right]-prefix[left])
        n,m=vals
        percent=100*m/np.where(n>0,n,np.nan)
        keep=(n>0).all(1)
        obs=scores[scores.unit.eq(code)].set_index('method')
        for method,q in [('Equal sites',percent),('Both observed',percent[keep])]:
            np.testing.assert_allclose(np.nanmean(q,axis=0),obs.loc[method,['boundary','interior']].to_numpy(float))
    return dict(maps=5,verified_profiles=38,robustness_tests=len(tests))


def check_domains():
    """Check membership, coverage and independent arithmetic for the added panels."""
    from domain_methylation import from_cache
    from domain_maps import SETS
    from measure import holm
    from math import comb

    raw = read('runx_counts')
    groups = raw.groupby(['study','arm']).unit.nunique()
    assert sorted(groups) == [5,7,38] and len(raw)==50*140
    curves = read('runx_tracks')
    assert len(curves)==420 and curves.modified.isna().equals(curves.n.lt(4))
    # Sum unsmoothed bins at RUNX1 and compare with the original local and
    # external computations from independently aggregated source tables.
    center = raw.query('start>=34620000 and end<=34660000').groupby('unit')[['m','h','total']].sum()
    pairs = read('locus_pairs')
    obs = pairs[pairs.locus.eq('RUNX1')].set_index('unit')
    np.testing.assert_allclose(100*(center.m+center.h)/center.total,obs.loc[center.index,'boundary'])
    subjects = obs[obs.study==STUDY]
    observed = subjects.groupby('arm').difference.mean()
    gap = observed.Leukemia-observed.Controls
    null = []
    for ix in itertools.combinations(subjects.index,5):
        null.append(subjects.drop(list(ix)).difference.mean()-subjects.loc[list(ix)].difference.mean())
    check = read('edge_contrasts').query("region=='RUNX1'").iloc[0]
    assert len(null) == 792 and np.isclose(gap,check.delta)
    assert np.isclose(np.mean(np.abs(null)>=abs(gap)-1e-8),check.p)
    np.testing.assert_allclose(pairs.boundary-pairs.interior,pairs.difference,atol=1e-7)
    assert len(pairs)==50+4*37

    inventory = read('remap_cohorts')
    faces = read('remap_hic_axes')
    assert len(inventory)==52 and faces.maps.sum()==52 and len(faces)==44
    assert sorted(faces[faces.group=='Healthy BM'].maps)==[3,4,4]
    tests = read('remap_tests')
    for test in tests.itertuples():
        sub = faces[faces.series==test.series]
        assert sub.group.eq(test.first).sum()==test.n1 and sub.group.eq(test.second).sum()==test.n2
        assert test.exact and test.assignments==comb(len(sub),test.n1)
        assert abs(test.p*test.assignments-round(test.p*test.assignments))<1e-7
        assert sub[['PC1','PC2']].mean().abs().max()<1e-7
    np.testing.assert_allclose(holm(tests.p.to_numpy()),tests.holm_p)

    d = read('remap_coverage')
    m = read('blood_profiles')
    z = from_cache(d,m)
    people = m.subtype.ne('Control').to_numpy()
    assert z.shape==(53,2,len(d),3)
    np.testing.assert_array_equal(d.minimum,z[people,:,:,0].min((0,1)))
    assert d.retained.equals(d.minimum.ge(50))
    assert d.chr.between(1,22).all() and d.start.lt(d.end).all()
    # Direct public CpG grid slices at a subset of intervals from all five maps.
    g = np.load(CACHE/'coordinate_grid.npy',mmap_mode='r')
    grid = coords(g[:,0],g[:,1])
    for (study,group),regions in d.groupby(['series','group']):
        assert (study,group) in SETS
        for typ in ['B-ALL','AML']:
            i=m.index[m.group.eq(typ)&m.study.eq(PUBLIC)][0]
            arr=np.memmap(CACHE/(m.unit.iloc[i]+'.counts'),mode='r',dtype='<u2').reshape(-1,3)
            for r in regions.iloc[::250].itertuples():
                a,b=grid.searchsorted(coords(r.chr,[r.start,r.end]))
                np.testing.assert_array_equal(arr[a:b].sum(axis=0),z[i,0,r.Index])
    # Check the new pooled scores against the sample-level data. Reconstruct
    # the explained variance from the residual diagnosis labels on all axes.
    from pooled_domains import pooled_kernel
    pooled = read('pooled_axes')
    info = m.loc[people].reset_index(drop=True)
    pd.testing.assert_frame_equal(pooled[info.columns],info)
    assert pooled.subtype.value_counts().to_dict()=={'ALL':18,'AML':28}
    assert pooled.groupby('study')[['PC1','PC2']].mean().abs().max().max() < 1e-8
    labels = pooled.subtype.eq('ALL').astype(float)
    residual = (labels-labels.groupby([info.study,info.tissue]).transform('mean')).to_numpy()
    checks=read('pooled_tests')
    assert len(checks)==4 and checks.assignments.eq(20000).all()
    for test in checks.itertuples():
        idx=int(test.position=='Shifted')
        K,n = pooled_kernel(z[people,idx],d,info,test.scaled)
        assert n==test.intervals==6841 and test.profiles==46
        np.testing.assert_allclose(test.R2,(residual@K@residual)/(residual@residual)/np.trace(K))
        if test.scaled and idx==0:
            for pc in ['PC1','PC2']:
                score=pooled[pc].to_numpy()
                eigenvalue=pooled[pc+'_pct'].iloc[0]/100
                np.testing.assert_allclose(score@score,eigenvalue)
                np.testing.assert_allclose(K@score,eigenvalue*score,atol=1e-9)
    np.testing.assert_allclose(holm(checks.p.to_numpy()),checks.holm_p)
    example=read('example_AML_methylation')
    assert example.gene.nunique()==6 and len(example)==6*46
    tests = read("example_AML_tests")
    assert len(tests)==24 and not tests.duplicated(["study","gene","mark"]).any()
    np.testing.assert_allclose(tests.holm_p,holm(tests.p.to_numpy()))
    for test in tests.itertuples():
        obs = example[(example.study==test.study)&(example.gene==test.gene)]
        assert obs.unit.nunique()==test.n_ALL+test.n_AML
        design = pd.get_dummies(obs.tissue,dtype=float).assign(ALL=obs.subtype.eq("ALL").astype(float))
        target = 100*obs["m" if test.mark=="5mC" else "h"]/obs.calls
        np.testing.assert_allclose(np.linalg.lstsq(design,target,rcond=None)[0][-1],
                                   test.adjusted_ALL_minus_AML_pp)
        assert test.assignments==(9 if test.exact else 20000)
    null = read('pooled_null')
    assert null.groupby('position').shuffles.sum().eq(19999).all()
    assert len(null)==200 and (null.shuffles>=0).all()
    for name,obs in example.groupby('gene'):
        i,=d.index[(d.group=='AML')&(d.chr==obs.chr.iloc[0])&(d.start==obs.start.iloc[0])&(d.end==obs.end.iloc[0])]
        assert obs.unit.to_list()==info.unit.to_list() and d.retained[i]
        assert ((obs.start<=obs.tss)&(obs.tss<obs.end)).all()
        np.testing.assert_array_equal(z[people,0,i],obs[['calls','m','h']].to_numpy())
        np.testing.assert_allclose(obs.m_pct,100*obs.m/obs.calls)
        np.testing.assert_allclose(obs.h_pct,100*obs.h/obs.calls)
    contact=read('example_AML_contacts')
    assert len(contact)==190 and contact.maps.eq(5).all() and contact.chr.eq(5).all()
    assert np.isfinite(contact.median_log2_OE).all()
    glob=read('remap_global')
    axes=read('remap_axes')
    assert len(axes)==46 and axes.unit.is_unique
    assert set(axes.unit)==set(m.loc[people,'unit'])
    assert set(glob[glob.study==STUDY].assignments)=={9}
    np.testing.assert_allclose(holm(glob.p.to_numpy()),glob.holm_p)
    scores=read('remap_scores')
    tests=read('remap_transfer')
    assert len(scores)==9*36 and len(tests)==36
    for row in tests.itertuples():
        pick=scores[(scores.series==row.series)&(scores.group==row.group)&
                    (scores.mark==row.mark)&(scores.position==row.position)]
        assert pick.unit.nunique()==len(pick)==9
        v=pick.score.to_numpy()
        delta=pick[pick.subtype=='ALL'].score.mean()-pick[pick.subtype=='AML'].score.mean()
        diffs=[(v.sum()-v[list(k)].sum())/6-v[list(k)].mean() for k in itertools.combinations(range(9),3)]
        assert np.isclose(delta,row.delta) and np.isclose(np.mean(np.abs(diffs)>=abs(delta)-1e-8),row.p)
    np.testing.assert_allclose(holm(np.r_[read('blood_score_tests').p,tests.p])[8:],tests.holm_all)
    return dict(hic_maps=len(inventory),profiles=len(faces),runx_profiles=len(center),
                regions=len(d),jointly_covered=int(d.retained.sum()),transfer_tests=len(tests))


def verify():
    sources()
    pixels = contacts()
    tested,highlighted = signals()
    n = modules()
    print('Verified 5 loci, blood and marrow labels, Hi-C, domain ranks and exact label permutations.')
    return dict(pixels=pixels,bin_tests=tested,descriptive_losses=highlighted,domains=n,
                display=verify_display(),remap=check_domains())


if __name__=='__main__':
    verify()
