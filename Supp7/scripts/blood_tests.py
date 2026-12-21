"""Independent tests for local blood profiles, the public ONT cohort and public Hi-C.

A bin is a display unit. Tests permute labels of people or accession profiles,
never individual CpGs. Public profiles have no matched healthy comparison.
"""
from math import comb
from itertools import combinations
from functools import lru_cache
import re

import numpy as np
import pandas as pd
from scipy import stats

from blood_counts import FILES, STUDY, PUBLIC, OUT8, WORK, save

MARKS = ['5mC','5hmC']


@lru_cache(None)
def weights(n,k):
    # One row per assignment of the k first-group labels. Two-sided tests
    # count ties, including the observed assignment, at full precision.
    z = np.full((comb(n,k),n), -1/(n-k))
    for i,c in enumerate(combinations(range(n),k)):
        z[i,list(c)] = 1/k
    return z


def permute(x,g):
    a, b = x[g], x[~g]
    delta = a.mean(0)-b.mean(0)
    null = weights(len(x),len(a)) @ x
    p = (np.abs(null) >= np.abs(delta)-1e-10).mean(0)
    return delta,p


def adjust(a,col='p'):
    keep = a[col].notna()
    a.loc[keep,'q'] = stats.false_discovery_control(a.loc[keep,col].to_numpy())
    return a


def bin_tests():
    a = pd.read_table(OUT8/'blood_tracks.tsv')
    b = a[a.study==STUDY].copy()
    b['arm'] = np.where(b.subtype=='Control','Controls','Leukemia')
    rows, means = [], []
    for (gene,c,l,r),d in b.groupby(['locus','chr','start','end']):
        pos = dict(locus=gene,chr=c,start=l,end=r)
        for arm in ['Controls','Leukemia','ALL','AML']:
            h = d[d.arm.eq(arm)|d.subtype.eq(arm)].dropna(subset=['m_pct'])
            need = {'Controls':4,'Leukemia':4,'ALL':3,'AML':2}[arm]
            ok = len(h)>=need
            means.append(dict(**pos,arm=arm,n=len(h),median_calls=h.total.median(),
                              m=h.m_pct.mean() if ok else np.nan,h=h.h_pct.mean() if ok else np.nan))
        for var,mark in zip(['m_pct','h_pct'],MARKS):
            for subset in ['Blood and marrow','Peripheral blood']:
                h = d.dropna(subset=[var])
                if subset=='Peripheral blood':
                    h = h[h.tissue=='Peripheral blood']
                g = h.arm.eq('Leukemia').to_numpy()
                n, k = g.sum(), (~g).sum()
                use = n>=(4 if subset=='Blood and marrow' else 3) and k>=4
                delta,p = permute(h[var].to_numpy(),g) if use else (np.nan,np.nan)
                rows.append(dict(**pos,mark=mark,subset=subset,cases=n,controls=k,
                                 delta=delta,p=p))
    t = pd.DataFrame(rows)
    # One family across the five loci, both marks and both specimen sets.
    adjust(t)
    t['loss'] = (t.mark=='5mC') & (t.delta<=-5)
    save(t,'blood_bin_tests')
    save(pd.DataFrame(means),'blood_means')
    # A single illustrated band may encompass several adjacent bins.
    files = []
    for (locus,chrom),v in t[(t.subset=='Blood and marrow')&t.loss].groupby(['locus','chr']):
        for _,g in v.groupby(v.start.ne(v.end.shift()).cumsum()):
            pb = t[(t.locus==locus)&(t.mark=='5mC')&(t.subset=='Peripheral blood')&
                   t.start.isin(g.start)]
            files.append(dict(locus=locus,chr=chrom,start=g.start.min(),end=g.end.max(),
                              bins=len(g),min_delta=g.delta.min(),mean_delta=g.delta.mean(),
                              min_q=g.q.min(),blood_evaluable=pb.p.count(),
                              blood_lower=(pb.delta<0).sum()))
    save(pd.DataFrame(files),'blood_losses')


def public_hic():
    """Reanalyse published PC coordinates, using every axis and no CIMP cases."""
    a = pd.read_excel(FILES/'7.xlsx',sheet_name='Fig7A',index_col=0)
    a.index = a.index.astype(str)
    files = (FILES/'biostudies.json').read_text()
    lab = {sid:g for g,tag in [('AML','AML_ctrl'),('T-ALL','TALL')]
           for sid in re.findall('HiC_'+tag+r'_(\d+)\.hic',files)}
    a = a.loc[list(lab)].sort_index()
    group = np.array([lab[i] for i in a.index])
    pick = group=='T-ALL'
    assert len(a)==9 and pick.sum()==4 and a.shape[1]==21
    x = a.to_numpy()
    # With fixed group sizes, centroid separation is monotone in pseudo-F.
    null = np.sum((weights(len(a),4)@x)**2, axis=1)
    obs = np.sum((x[pick].mean(0)-x[~pick].mean(0))**2)
    frac = obs*4*5/9/np.square(x-x.mean(0)).sum()
    p = (null>=obs-1e-10).mean()
    save(a.reset_index().assign(subtype=group),'HiC_axes')
    save(pd.DataFrame([dict(assay='E-MTAB-13122',T_ALL=4,AML=5,axes=21,
                            R2=frac,permutations=len(null),p=p)]),'HiC_subtypes')
    d = pd.read_excel(FILES/'7.xlsx',sheet_name='Fig7C')
    d = d[d.type=='AML vs T-ALL'].copy()
    assert d.value.sum()==4519 and d.variable.nunique()==3
    save(d,'HiC_affected')


def public_effect(x,m):
    """Adjusted ALL minus AML means with specimen type as an additive covariate."""
    design = np.column_stack([np.ones(len(m)), m.subtype=='ALL', m.tissue=='BM'])
    cov = np.linalg.inv(design.T @ design)
    beta = cov @ design.T @ x
    df = len(m)-design.shape[1]
    se = np.sqrt(cov[1,1]*np.square(x-design@beta).sum(0)/df)
    return beta[1], 2*stats.t.sf(np.abs(beta[1]/np.maximum(1e-10,se)),df)


def subtypes():
    m = pd.read_table(OUT8/'blood_profiles.tsv')
    domains = pd.read_table(OUT8/'blood_domains.tsv')
    d = np.load(WORK/'blood_domains.npz')
    assert np.array_equal(m.unit,d['units']) and np.array_equal(domains.hg19,d['regions'])
    x = d['counts'][:,0]
    pub = m.study.eq(PUBLIC).to_numpy()
    local = (~pub)&m.subtype.ne('Control').to_numpy()
    is_all = m.subtype.eq('ALL').to_numpy()
    # The common feature universe depends only on coverage. Local diagnoses
    # are not used to rank domains or define high and low methylation panels.
    keep = x[pub|local,:,0].min(0) >= 50
    regions = domains.loc[keep].copy().reset_index(drop=True)
    raw = x[:,keep,0]
    tests, scores, means, regions_out = [], [], [], []
    for j,mark in enumerate(MARKS):
        values = 100*x[:,keep,j+1]/np.where(raw>=50,raw,np.nan)
        # Relative profiles control for global differences in modification rate.
        y = values-np.nanmean(values,axis=1,keepdims=True)
        a = regions[['chr','start','end','hg19','HiC_log2_T_ALL_AML']].copy()
        a['mark'] = mark
        a['external_delta'],a['external_p'] = public_effect(y[pub],m[pub])
        # The public cohort includes one early T-cell precursor ALL sample.
        only_b = pub & m.group.ne('ETP-ALL').to_numpy()
        a['B_ALL_delta'],_ = public_effect(y[only_b],m[only_b])
        a['study_delta'],a['study_p'] = permute(y[local],is_all[local])
        a['study_raw_delta'],_ = permute(values[local],is_all[local])
        a['external_raw_delta'],_ = public_effect(values[pub],m[pub])
        for ix, name in [(pub,'external'),(local,'study')]:
            for k in ['ALL','AML']:
                a[name+'_'+k] = values[ix&m.subtype.eq(k).to_numpy()].mean(0)
        # Compare TADs with opposite directions of public Hi-C inclusion.
        # This uses *no* local or external methylation to select the two sets.
        # The second score uses public nanopore methylation for ranking only.
        for source,field,number in [('Hi-C','HiC_log2_T_ALL_AML',100),
                                    ('GSE280090','external_delta',10)]:
            order = np.argsort(a[field].to_numpy(),kind='stable')
            low,high = order[:number],order[-number:]
            a[source+'_rank'] = 0
            a.loc[low,source+'_rank'] = -1
            a.loc[high,source+'_rank'] = 1
            score = values[:,high].mean(1) - values[:,low].mean(1)
            for i in np.where(local|pub)[0]:
                scores.append(dict(study=m.study[i],unit=m.unit[i],tissue=m.tissue[i],
                                   group=m.group[i],subtype=m.subtype[i],selection=source,
                                   per_tail=number,mark=mark,score=score[i]))
            for ix,study in [(local,STUDY),(pub,PUBLIC)]:
                if study==PUBLIC and source=='GSE280090':
                    continue  # Training-set performance would be circular.
                v = score[ix]
                g = is_all[ix]
                if study==PUBLIC:
                    delta,p = public_effect(v,m[ix])
                else:
                    delta,p = permute(v,g)
                tests.append(dict(study=study,selection=source,per_tail=number,mark=mark,
                                  ALL_n=g.sum(),AML_n=(~g).sum(),ALL_mean=v[g].mean(),
                                  AML_mean=v[~g].mean(),delta=delta,p=p))
        for k in np.flatnonzero(a['GSE280090_rank']):
            for i in np.flatnonzero(pub|local):
                means.append(dict(unit=m.unit[i],study=m.study[i],group=m.group[i],
                                  subtype=m.subtype[i],chr=a.chr[k],start=a.start[k],
                                  end=a.end[k],hg19=a.hg19[k],mark=mark,n=int(raw[i,k]),
                                  pct=values[i,k],centered=y[i,k]))
        regions_out.append(a)
    a = pd.concat(regions_out, ignore_index=True)
    for name in ['external','study']:
        a[name+'_q'] = stats.false_discovery_control(a[name+'_p'].to_numpy())
    save(a,'blood_subtypes')
    # Keep spatial dependence among all selected TADs. A binomial test treating
    # neighbouring domains as independent would exaggerate the evidence.
    concordance, tiles = [], []
    for j,mark in enumerate(MARKS):
        h = a[a.mark==mark]
        pick = (h.external_q<.05).to_numpy()
        if not pick.any():
            continue
        for ix in [pub, local]:
            prof = 100*x[ix][:,keep,j+1] / raw[ix]
            prof -= prof.mean(1,keepdims=True)
            # Center each region within each study so protocol differences
            # between cohorts cannot determine the color of an entire block.
            z = stats.zscore(prof[:,pick],axis=0,ddof=1)
            info = h.loc[pick,['hg19','external_delta']].copy()
            info['mark'] = mark
            for i,row in enumerate(m[ix].itertuples()):
                tiles.append(info.assign(unit=row.unit,study=row.study,subtype=row.subtype,
                                         tissue=row.tissue,z=z[i],centered=prof[i,pick]))
        vals = 100*x[local][:,keep,j+1] / raw[local]
        vals -= vals.mean(1,keepdims=True)
        g = is_all[local]
        null = weights(len(vals),g.sum()) @ vals[:,pick]
        direction = np.sign(h.external_delta.to_numpy()[pick])
        match = (null*direction>0).sum(1)
        observed = int((h.study_delta.to_numpy()[pick]*direction>0).sum())
        tests.append(dict(study=STUDY,selection='Direction at external q < 0.05',
                          mark=mark,ALL_n=g.sum(),AML_n=(~g).sum(),agree=observed,
                          domains=pick.sum(),p=(match>=observed).mean()))
        concordance.extend(dict(mark=mark,assignment=i+1,matches=count,N=pick.sum())
                           for i,count in enumerate(match))
    save(pd.DataFrame(concordance),'blood_concordance_null')
    save(pd.concat(tiles,ignore_index=True),'blood_tad_heatmap')
    tests = pd.DataFrame(tests)
    order = np.argsort(tests.p.to_numpy())
    tests.loc[order,'holm'] = np.minimum(1,np.maximum.accumulate(
        tests.p.to_numpy()[order]*np.arange(len(tests),0,-1)))
    save(tests,'blood_score_tests')
    save(pd.DataFrame(scores),'blood_scores')
    save(pd.DataFrame(means),'blood_module_values')


if __name__=='__main__':
    bin_tests()
    public_hic()
    subtypes()
