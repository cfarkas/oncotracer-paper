"""Independent checks on figure inputs and the two positional tests."""
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control

from study_paths import FIG, OUT8


def table(name, source=False):
    folder = OUT8 if source else FIG/'position_results'
    return pd.read_table(folder/(name+'.tsv'))


def verify_corrections(name):
    t = table(name)
    p = t.p.to_numpy()
    assert ((p > 0) & (p <= 1)).all()
    order = p.argsort()
    bound = np.minimum(1, np.maximum.accumulate(np.sort(p)*np.arange(len(p),0,-1)))
    np.testing.assert_allclose(bound,t.p_Holm.to_numpy()[order],rtol=1e-7)
    np.testing.assert_allclose(false_discovery_control(p),t.q_BH,rtol=1e-7)
    return t


def check_effect(d, col, row):
    """Fit an independent linear model with one intercept per study/specimen."""
    design = pd.get_dummies(d.study+' '+d.tissue, dtype=float)
    design['ALL'] = d.subtype.eq('ALL').astype(float)
    beta, _, rank, _ = np.linalg.lstsq(design, d[col], rcond=None)
    assert rank == design.shape[1]
    assert (d.subtype.eq('ALL').sum(),d.subtype.eq('AML').sum()) == (row.n_first,row.n_second)
    np.testing.assert_allclose(beta[-1],row.delta_pp,atol=1e-7)


def verify():
    loci = verify_corrections('joint_loci')
    assert len(loci)==12 and loci.exact.all()
    for row in loci.itertuples():
        d = table('example_AML_methylation',True)
        d = d[d.gene.eq(row.gene)]
        assert len(d)==d.unit.nunique()==46
        check_effect(d, {'5mC':'m_pct','5hmC':'h_pct'}[row.mark],row)
    heat = table('blood_tad_heatmap',True)
    assert heat.groupby('mark').hg19.nunique().to_dict()=={'5mC':66,'5hmC':79}
    assert heat.hg19.nunique()==140 and len(heat)==46*145
    assert not heat.duplicated(['unit','mark','hg19']).any()
    assert heat.groupby(['study','mark','hg19']).z.mean().abs().max()<1e-7

    tests = verify_corrections('spatial_tests')
    assert len(tests)==2295
    verify_corrections('within_subtype')
    prof = table('spatial_profiles')
    np.testing.assert_allclose(prof.boundary-prof.interior,prof.boundary_minus_interior,atol=2e-7)
    d = prof.query("reference=='Insulation Strong' and weighting=='Calls' and mark=='5mC' and subtype!='Control'")
    assert d.candidate_pairs.eq(2602).all() and len(d)==d.unit.nunique()==46
    assert d.boundary_minus_interior.between(-25,0).all()
    for row in tests.query("reference=='Insulation Strong' and weighting=='Calls' and mark=='5mC' and population=='Pooled'").itertuples():
        check_effect(d, row.endpoint,row)
    ref = table('pairs',True).query("design=='Insulation Strong'")
    assert len(ref)==2602 and ref.gap_edge_bp.max()<=5000 and ref.gap_inside_bp.min()>=100000
    drops = table('strong_influence').query("population=='Pooled'")
    assert len(drops)==1+22+46 and np.isfinite(drops.delta_pp).all()

    scan = verify_corrections('domain_scan')
    assert len(scan)==44190
    h = table('example_profiles')
    assert h.unit.nunique()==len(h)==43 and h.gap_5hmC.between(-6.5,6.5).all()
    assert (h[['boundary_calls','interior_calls']]>=20).all().all()
    gap = 100*(h.boundary_h/h.boundary_calls-h.interior_h/h.interior_calls)
    np.testing.assert_allclose(gap,h.gap_5hmC,atol=1e-7)
    best = scan.query("population=='Pooled' and endpoint=='boundary_minus_interior'").nsmallest(1,'p').iloc[0]
    assert best.exact and best.mark=='5hmC' and best.chr==7
    assert h.start.eq(best.start).all() and h.end.eq(best.end).all()
    check_effect(h,'gap_5hmC',best)
    genes = table('example_genes').set_index('gene')
    assert genes.loc[['HOXA9','HOXA10'],'pos'].between(best.end-20000,best.end-1).all()
    print(f'Checked {len(loci)} pooled locus tests, {len(tests):,} spatial tests and {len(scan):,} regional tests.')


if __name__=='__main__':
    verify()
