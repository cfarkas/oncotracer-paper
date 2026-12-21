"""Independent count and inference checks on the saved tables and source calls."""
import json
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from features import OUT8, RAW8, FIG, LOCI, WORK, SAMPLES, MAPS, coords, positions, states
from sources import digest, check


def table(name):
    return pd.read_table(OUT8 / (name+'.tsv'))


def check_designs():
    a = pd.read_table(OUT8/'motifs.tsv.gz')
    a = a[a.eligible].reset_index(drop=True)
    assert a.ChIP.all() and (a.CpGs>0).all() and not a.dup.any()
    z = coords(a.chr,a.mid)
    assert (np.diff(z)>=200).all()
    designs = table('designs').set_index('design')
    allpairs = table('pairs')
    for name,q in allpairs.groupby('design'):
        i,j = q.edge.to_numpy(),q.interior.to_numpy()
        assert len(np.unique(np.r_[i,j]))==2*len(q)==2*designs.loc[name,'n_pairs']
        for key in ['chr','promoter','island']:
            np.testing.assert_array_equal(a[key].to_numpy()[i],a[key].to_numpy()[j])
        assert q.gap_edge_bp.max()<=designs.loc[name,'window_bp'] and q.gap_inside_bp.min()>=100000
        assert np.all(abs(q.edge_mid-q.endpoint)==q.gap_edge_bp)
        assert np.all(q.edge_mid==a.mid.to_numpy()[i]) and np.all(q.interior_mid==a.mid.to_numpy()[j])
    for design in ['GM12878 20 kb','Cortex 20 kb']:
        assert designs.loc[design,'max_abs_SMD']<.05
    return z


def independently_count(z):
    # No nearest-site assignment here. Directly sum calls in each nonoverlapping interval.
    verified = []
    for sid in ['LocalStudyf9d1179569eaaa41','LocalStudy6f449086d666035d','LocalStudya2d6a6a8276176f8','LocalStudy82fd026e552a04d5']:
        d = positions(sid)
        st = states(d)
        expect = np.load(WORK/(sid+'.npz'))['counts'][:,3:10].sum(1)
        for col in (1,2,3):
            r=d[st==col]
            x=np.sort(coords(r['chr'],r['pos']))
            sums=np.searchsorted(x,z+100)-np.searchsorted(x,z-100)
            np.testing.assert_array_equal(sums,expect[:,col-1])
        verified.append(sid)
    return verified


def verify():
    from verify_extension import verify_extension
    check()
    verify_extension()
    from check_blood import verify as verify_blood
    blood = verify_blood()
    data = table('by_person')
    primary = table('comparisons').query('primary == True').copy()
    raw=[]
    participants={}
    for row in primary.itertuples():
        x=data[(data.design==row.design)&(data.method==row.method)&(data.mark==row.mark)].dropna()
        assert len(x)==x.donor.nunique()==row.n
        assert not x.difference.eq(0).any() and not x.difference.abs().duplicated().any()
        assert np.isclose(x.difference.mean(),row.difference)
        p = wilcoxon(x.boundary,x.interior,alternative='two-sided',method='exact').pvalue
        assert np.isclose(p,row.p)
        raw.append(p)
        participants[row.cohort]=row.n
    order=np.argsort(raw)
    vals=np.minimum(1,np.maximum.accumulate(np.sort(raw)*np.arange(4,0,-1)))
    np.testing.assert_allclose(primary.holm_p.to_numpy()[order],vals)
    assert table('case_control').labelings.tolist()==[120,120]
    assert table('libraries')['sample'].nunique()==27
    assert participants=={'CNS':9,'Blood / marrow':16}
    for locus,(ref,filename,c,lo,hi) in LOCI.items():
        a=table('HiC').query("locus==@locus")
        m=np.asarray(json.loads((RAW8/filename).read_text())['data'])
        assert len(a)==1540
        for r in a.itertuples():
            i=(r.bin1-lo)//25000
            j=(r.bin2-lo)//25000
            assert r.observed==m[i:i+2,j:j+2].sum()
    for r in table('orientation').itertuples():
        assert r.outward+r.inward+r.same==r.with_pair<=r.targets
    checked=independently_count(check_designs())
    report=dict(blood=blood,primary_significance='SciPy exact signed rank and Holm correction checked',
                complete_calls_checked=checked, participants=participants, paired_designs=len(table('designs')),
                locus_contact_pixels_checked=3080, inputs={p.name:digest(p) for p in sorted(OUT8.iterdir()) if p.is_file()})
    (FIG/'provenance/analysis_checks.json').write_text(json.dumps(report,indent=2)+'\n')
    print('Counts, matching, cohort size, four tests and two contact maps verified.')


if __name__=='__main__':
    verify()
