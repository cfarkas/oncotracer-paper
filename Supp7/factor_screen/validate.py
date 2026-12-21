"""Validate the publication tables without opening participant-level reads."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control

ROOT = Path(__file__).resolve().parent


def read(name):
    return pd.read_table(ROOT/(name+'.tsv'))


def check_adjustment(d):
    p = d.p.to_numpy()
    order = p.argsort()
    np.testing.assert_allclose(d.holm.to_numpy()[order],
        np.minimum(1., np.maximum.accumulate(np.sort(p)*np.arange(len(d),0,-1))))
    np.testing.assert_allclose(d.q, false_discovery_control(p))


def run():
    models, qc, d, b = map(read, ['models','eligibility','contrasts','public_B_ALL'])
    assert len(models)==841 and models.matrix.nunique()==len(models)
    assert set(qc.matrix)==set(models.loc[models.hits>0,'matrix'])
    assert qc.matrix.nunique()==754
    assert np.array_equal(qc.eligible, (qc.pairs>100)&(qc.min_calls>=50)&(qc.max_smd<=.1))
    key = ['matrix','symbol','design','track']
    for screen in [d,b]:
        assert len(screen)==2398 and not screen.duplicated(key+['mark']).any()
        assert screen[key].equals(d[key])
        check_adjustment(screen)
        both = screen.groupby(key).mark.nunique()
        assert (both==2).all() and set(both.index)==set(qc.loc[qc.eligible].set_index(key).index)
    np.testing.assert_allclose(d.delta_pp, d.near_delta-d.distant_delta, atol=1e-9)
    pos = read('positions')
    assert len(pos)==4796 and not pos.duplicated(key+['mark','position']).any()
    np.testing.assert_allclose(pos.q,false_discovery_control(pos.p))
    np.testing.assert_allclose(pos.q_BY,false_discovery_control(pos.p,method='by'))
    combined = false_discovery_control(np.r_[pos.p,d.p])
    np.testing.assert_allclose(pos.q_joint,combined[:len(pos)])
    np.testing.assert_allclose(pos.q_interaction_joint,np.repeat(combined[len(pos):],2))
    np.testing.assert_allclose(pos.delta_pp,pos.ALL_adjusted-pos.AML_adjusted,atol=2e-9)
    assert np.array_equal(pos.volcano,pos.position.eq('distant') & pos.mark.eq('5mC'))
    volcano = pos[pos.volcano]
    assert len(volcano)==1199 and np.isfinite(volcano.log2_fold).all()
    np.testing.assert_allclose(volcano.log2_fold,np.log2(volcano.ALL_adjusted/volcano.AML_adjusted),atol=1e-10)
    assert np.array_equal(pos.at_least_5pp,pos.delta_pp.abs()>=5)
    assert np.array_equal(pos.highlight_A,pos.volcano & pos.q.lt(.05))
    assert set(pos[pos.highlight_A].symbol)=={'EBF1','HES1','ZBTB7A'}
    assert set(pos[pos.highlight_A & pos.at_least_5pp].symbol)=={'EBF1','HES1'}
    assert volcano.matrix.nunique()==697
    assert len({name for label in volcano.symbol for name in label.split('::')})==596
    assert (pos.q<.05).sum()==4 and (pos.q_BY<.05).sum()==0
    assert (d.q<.05).sum()==90 and (pos.loc[pos.q<.05,'q_joint']<.05).all()
    assert not ((d.mark=='5mC') & d.stronger_abs & (d.q_magnitude<.05)).any()
    leaders=d.query("q_distant<.05 and mark=='5mC'")
    assert set(leaders.symbol)=={'EBF1','HES1','ZBTB7A'}
    checks=read('sensitivity')
    assert len(checks)==len(d[(d.q<.05)|(d.q_distant<.05)])==91
    assert (checks.local_permutations==9).all() and (checks.local_p>=1/9-1e-9).all()
    effects=read('display_effects')
    assert len(effects)==8 and (effects.low<effects.high).all()
    profiles=read('display_profiles')
    blocks=profiles.groupby(['symbol','study','tissue','subtype']).size().unstack(fill_value=0)
    assert (blocks.min(axis=1)>0).sum()==16
    for row in effects.itertuples():
        sub=profiles[profiles.symbol.eq(row.symbol)]
        assert len(sub)==sub.profile.nunique()==46
        means=sub.groupby(['study','tissue','subtype'])[row.position].mean().unstack().dropna()
        ns=blocks.loc[row.symbol].loc[means.index]
        weights=ns.prod(axis=1)/ns.sum(axis=1)
        for diagnosis in ('ALL','AML'):
            estimate=getattr(row,diagnosis.lower()+'_adj')
            np.testing.assert_allclose(np.average(means[diagnosis],weights=weights),estimate,atol=1e-9)
            assert 0<=getattr(row,diagnosis.lower()+'_low')<estimate<getattr(row,diagnosis.lower()+'_high')<=100
        np.testing.assert_allclose(np.average(means.ALL-means.AML,weights=weights),row.difference,atol=1e-9)
    traces = read('methylation_tracks')
    assert (traces.groupby(['symbol','position','group']).offset_bp.nunique()==11).all()
    upper=traces.group.map({'ALL':18,'AML':28})
    assert (traces.n<=upper).all() and (traces.n[traces.offset_bp==0]==upper[traces.offset_bp==0]).all()
    for site in traces.query('offset_bp==0').itertuples():
        row = leaders.set_index('symbol').loc[site.symbol]
        suffix = site.position.lower()
        np.testing.assert_allclose(site.mean_5mC,row[site.group.lower()+'_'+suffix])
        np.testing.assert_allclose(site.adjusted_all_minus_aml,row[suffix+'_delta'])
    lead = read('lead_profiles')
    assert len(lead)==lead.profile.nunique()==46
    assert lead.symbol.eq('HES1').all()
    for _,group in lead.groupby('subtype'):
        r = leaders.set_index('symbol').loc[lead.symbol.iloc[0]]
        np.testing.assert_allclose(group.boundary.mean(),r[group.subtype.iloc[0].lower()+'_near'])
        np.testing.assert_allclose(group.interior.mean(),r[group.subtype.iloc[0].lower()+'_distant'])
    maps = read('maps')
    assert len(maps)==5*8*2*171 and np.isfinite(maps.log2_OE).all()
    assert (maps.groupby(['series','symbol','group','position']).size()==171).all()
    bins=read('contact_qc')
    assert (bins.eligible_for_display==(bins.complete_pairs>100)).all()
    assert set(leaders.symbol)&set(bins[bins.eligible_for_display].symbol)=={'HES1','EBF1'}
    units = read('insulation')
    assert units.donor.nunique()==44 and len(units)==44*8
    assert (units.near_minus_distant<0).all()
    np.testing.assert_allclose(units.reduction_pct,100*(1-2**units.near/2**units.distant),atol=1e-7)
    tests = read('contact_tests')
    assert len(tests)==16 and (tests.q<.05).sum()==7
    np.testing.assert_allclose(tests.q,false_discovery_control(tests.p))
    assert tests.loc[tests['first']=='T-ALL','q'].min()>.05
    assert not (tests.loc[tests.q<.05,'delta_log2']>0).any()
    for name,rows in read('panel_tests').groupby('family'):
        if name!='Region screen':
            assert len(rows)==rows.n_tests.iloc[0]
            np.testing.assert_allclose(rows.q,false_discovery_control(rows.p))
    print('Verified 2,398 interactions, 4,796 position tests, the B-ALL subset, 44 Hi-C donors and panel statistics.')


if __name__=='__main__':
    run()
