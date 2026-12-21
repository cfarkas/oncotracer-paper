"""Statistics for the displayed profiles and original downstream tests.

Intervals are descriptive, conditional on study, tissue and disease totals.
Correction families are defined by the assays in the complete tables, before
choosing any short list for the figure.
"""
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control as bh
from contrasts import CASES, META, LOCAL, PUBLIC, OUT, MARKS, arrays, fitted, DESIGNS
from position_audit import blocks, KEY
from inputs import FIG, OUT8, TMP
from profiles import selected
from domain_positions import test
import match_sites as ms


def summaries():
    cases=META.loc[CASES].reset_index(drop=True)
    z=blocks(cases)
    denominator=sum(w for _,_,w in z)
    rng=np.random.default_rng(20261219)
    # Resample entire profiles within the eight informative cells. Every
    # outcome uses the same draw. Singleton cells cannot be resampled further.
    W=np.zeros((20000,len(cases)))
    for a,b,weight in z:
        for ix,sign in [(a,1),(b,-1)]:
            n=len(ix)
            boot=rng.multinomial(n,np.repeat(1/n,n),size=len(W))
            W[:,ix]=boot*sign*weight/(n*denominator)
    d=pd.read_table(OUT/'contrasts.tsv')
    ref=d.query("matrix=='MA0139.1' and mark=='5mC' and design=='Insulation Strong' and track=='All motifs'")
    pos=pd.read_table(OUT/'positions.tsv')
    restricted=pd.read_table(OUT/'public_B_ALL.tsv')
    hits=pd.concat([selected(),ref]).set_index(KEY)
    strata=(cases.study+' '+cases.tissue)
    n=cases.groupby([strata,'subtype']).size().unstack(fill_value=0)
    assert tuple(n.loc[n.min(axis=1)>0].sum())==(15,28)
    results=[]
    display=[]
    ms.setup()
    for row in hits.reset_index().itertuples():
        key=tuple(getattr(row,name) for name in KEY)
        pct,equal=arrays(row)
        v=pct[:,:,0]
        with np.load(TMP/('m_'+row.matrix+'.npz')) as saved:
            tag=row.track[0]+str(DESIGNS.index(row.design))
            sites=saved[tag+'sites']
            totals=saved[tag+'totals']
        # Recount both groups of CpGs and examine dependence on any chromosome.
        counts=ms.query(sites).astype('i8')
        assert np.array_equal(counts.sum(axis=1),totals)
        from study_paths import STRIDE
        chromosomes=sites[:,0]//STRIDE
        chrs=np.unique(chromosomes)
        vdrop=[]
        for chrom in chrs:
            remainder=totals-counts[:,chromosomes==chrom,:].sum(axis=1)
            x=100*remainder[:,:,1]/np.where(remainder[:,:,0]>=50,remainder[:,:,0],np.nan)
            vdrop.append(x)
        # Independently compare the low-pass and public subsets. Paired indices
        # identify observations only within this figure.
        e=restricted.set_index(KEY).loc[key]
        local=test(META[CASES&LOCAL].reset_index(drop=True),v[CASES&LOCAL],enumerate_all=True)
        one=cases.copy()
        one['profile']=1+np.arange(len(cases))
        one['symbol']=row.symbol
        one['matrix']=row.matrix
        one['near']=v[CASES,0]
        one['distant']=v[CASES,1]
        one['near_calls']=totals[CASES,0,0]
        one['distant_calls']=totals[CASES,1,0]
        display.append(one.drop(columns='unit'))
        for i,location in enumerate(('near','distant')):
            m=pos[pos.position.eq(location)].set_index(KEY).loc[key]
            y=v[:,i]
            est,fdr=m.delta_pp,m.q
            # The positive and negative weights separately give the adjusted
            # diagnosis means. Use the same resamples as for the difference.
            draws_all=W.clip(min=0)@y[CASES]
            draws_aml=(-W).clip(min=0)@y[CASES]
            ci=np.quantile(draws_all-draws_aml,[.025,.975])
            all_ci=np.quantile(draws_all,[.025,.975])
            aml_ci=np.quantile(draws_aml,[.025,.975])
            drop=np.array([fitted(y,CASES & (np.arange(len(y))!=k)) for k in np.flatnonzero(CASES)])
            cv=np.array([fitted(data[:,i]) for data in vdrop])
            medians=np.average([np.median(y[CASES][a])-np.median(y[CASES][b]) for a,b,w in z],
                               weights=[w for a,b,w in z])
            assert abs(m.local_pp-local.delta_pp.iloc[i])<1e-7
            results.append(dict(**dict(zip(KEY,key)),pairs=row.pairs,position=location,
                                all_adj=m.ALL_adjusted,aml_adj=m.AML_adjusted,log2_fold=m.log2_fold,
                                all_low=all_ci[0],all_high=all_ci[1],aml_low=aml_ci[0],aml_high=aml_ci[1],
                                difference=est,low=ci[0],high=ci[1],p=m.p,q=fdr,q_joint=m.q_joint,q_BY=m.q_BY,
                                interaction=row.delta_pp,interaction_q=row.q,
                                local_pp=m.local_pp,local_p=local.p.iloc[i],public_pp=m.public_pp,
                                B_ALL_pp=e[location+'_delta'],B_ALL_q=e['q_'+location],
                                equal_sites_pp=fitted(equal[:,i,0]),median_pp=medians,
                                drop_min=drop.min(),drop_max=drop.max(),omit_chr_min=np.nanmin(cv),
                                omit_chr_max=np.nanmax(cv),valid_drops=np.isfinite(cv).sum(),
                                chromosomes=len(chrs)))
    pd.DataFrame(results).to_csv(OUT/'display_effects.tsv',sep='\t',index=False,float_format='%.12g')
    pd.concat(display).to_csv(OUT/'display_profiles.tsv',sep='\t',index=False,float_format='%.12g')


def panel_tests():
    # Preserve all rows in each published family, including non-displayed CNS
    # contrasts in the four primary tests. S7 uses the original analysis.
    def src(name):
        return pd.read_table(OUT8/(name+'.tsv'))
    frames=[]
    def add(name,frame,key,display=None):
        p=frame.p.to_numpy()
        ok=np.isfinite(p)
        ids=frame[key].astype(str).agg(' / '.join,axis=1).to_numpy()
        rows=pd.DataFrame(dict(family=name,test=ids[ok],n_tests=ok.sum(),p=p[ok],q=bh(p[ok])))
        if display is not None:
            rows['display']=np.asarray(display)[ok]
        frames.append(rows)
    c=src('comparisons').query('primary')
    add('Primary',c,['design','mark'],c.design.eq('GM12878 20 kb')&c.mark.eq('5mC'))
    e=src('extension_tests').query("endpoint=='Genome'")
    add('Public',e,['locus','source','mark'],e.source.eq('GSE280090')&e.mark.eq('5mC'))
    t=src('blood_score_tests')
    add('Concordance',t,['study','selection','per_tail','mark'],t.domains.notna())
    p=src('pooled_tests')
    add('Pooled',p,['position','scaled'],p.scaled)
    j=pd.read_table(FIG/'position_results/joint_loci.tsv')
    np.testing.assert_allclose(bh(j.p.to_numpy()),j.q_BH)
    add('AML loci',j,['gene','mark'],j.gene.eq('EBF1'))
    r=pd.read_table(FIG/'position_results/domain_scan.tsv')
    np.testing.assert_allclose(bh(r.p.to_numpy()),r.q_BH,atol=1e-8)
    show=r.query("population=='Pooled' and endpoint=='boundary_minus_interior' and chr==7 and "
                 "start==26670381 and end==27175379 and mark=='5hmC'")
    frames.append(pd.DataFrame(dict(family='Region screen',test='HOXA 5hmC',n_tests=len(r),
                                    p=show.p,q=show.q_BH,display=True)))
    a=pd.concat(frames,ignore_index=True)
    a.to_csv(OUT/'panel_tests.tsv',sep='\t',index=False,float_format='%.12g')
    print(a[a.display][['family','p','q']].to_string(index=False))


if __name__=='__main__':
    summaries()
    panel_tests()
