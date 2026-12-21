"""Check cross-study directions, spatial sensitivity and the two cell reference tables."""
from itertools import combinations, product
import numpy as np
import pandas as pd
from predict import inputs, OUT, ROOT, F7, STUDIES, save
from prepare import STEP
from contrasts import estimate


def transfer(values, results):
    """Permute people, keeping the 11 factor effects together in every draw."""
    ref=results.query("study=='GSE280090' and contrast=='Residual' and q<.05").set_index('factor')
    local=values.query("study=='This Study' and diagnosis!='Control'")
    summary=[]
    for rule in ('Explicit sources','Assign mixed to marrow'):
        m=local.drop_duplicates('unit').set_index('unit')[['study','diagnosis','tissue']]
        if rule=='Explicit sources':
            m=m[m.tissue!='Mixed'].copy()
        else:
            m=m.replace({'tissue':{'Mixed':'BM'}})
        z=local.pivot(index='unit',columns='factor',values='residual').loc[m.index,ref.index].values
        z*=np.sign(ref.estimate.values)
        groups=[list(combinations(ix,int((m.iloc[ix].diagnosis=='ALL').sum())))
                for ix in m.groupby('tissue').indices.values()]
        def score(meta):
            d=estimate(meta,z)[0]
            return (d>0).sum(),d.mean()
        observed=score(m)
        null=[]
        for allocation in product(*groups):
            labels=np.full(len(m),'AML')
            labels[np.concatenate(allocation)]='ALL'
            null.append(score(m.assign(diagnosis=labels)))
        a=np.array(null)
        summary.append(dict(rule=rule,people=len(m),factors=len(ref),assignments=len(a),
            agree=observed[0],p_agree_one_sided=(a[:,0]>=observed[0]).mean(),
            mean_signed=observed[1],p_mean_two_sided=(abs(a[:,1])>=abs(observed[1])-1e-10).mean()))
    save('transfer',pd.DataFrame(summary))
    print(pd.DataFrame(summary).to_string(index=False))


def spatial(m,w,c,a,d,results):
    """Leave out chromosomes and mask accepted local copy-number events."""
    events=pd.read_table(ROOT/'Fig1/source_data/accepted_cna_events.tsv').query("collection=='ONT'")
    n=len(a['factors'])
    k=list(a['factors']).index('EBF1')
    site,flank=[d[i].indices for i in (k,n+k)]
    rows=[]
    starts=1000*(a['sitekey']%STEP)
    for study in STUDIES:
        selected=(m.study==study)&(m.tissue!='Mixed')&(m.diagnosis!='Control')
        ids=np.flatnonzero(selected)
        meta=m.loc[selected]
        ref=a['ref'].astype(float)
        prepared=[]
        removed=0
        for i in ids:
            den,num=c[i,:2]
            r=num/np.maximum(1,den)-ref@w.iloc[i].values
            omit=np.zeros(len(r),bool)
            for e in events[events['sample'].eq(m.index[i])].itertuples():
                omit|=(a['chrom']==int(e.chrom))&(starts<e.end_1based)&(starts+1000>=e.start_1based)
            removed+=int(omit[np.r_[site,flank]].sum())
            prepared.append((r,den>0,omit))
        for case in ['All',*range(1,23)]+(['Mask CNA'] if study==STUDIES[0] else []):
            y=[]
            for r,covered,omit in prepared:
                keep=covered&(~omit if case=='Mask CNA' else (a['chrom']!=case if case!='All' else True))
                v=[r[k[keep[k]]].mean() for k in (site,flank)]
                y.append(100*(v[0]-v[1]))
            effect=estimate(meta,np.array(y))[0]
            rows.append(dict(study=study,omit=case,residual=effect,masked_bin_profiles=removed if case=='Mask CNA' else 0))
            if case=='All':
                target=results.query("study==@study and contrast=='Residual' and factor=='EBF1'").estimate.item()
                np.testing.assert_allclose(effect,target,atol=1e-7)
    out=pd.DataFrame(rows)
    save('spatial_checks',out)
    print(out.groupby('study').residual.agg(['min','max']),out.loc[out.omit=='Mask CNA'])


def references(a,d):
    """Rank example factors by between-lineage variation in Figure 7 only."""
    v=pd.read_table(F7/'source_data/supercell_factors.tsv').query('eligible')
    names=v.groupby('factor').size().loc[lambda x:x==126].index.intersection(a['factors'])
    x=v[v.factor.isin(names)].groupby(['factor','cell']).regional_shift_pp.mean().unstack()
    x['spread']=x.std(axis=1)
    x=x.sort_values('spread',ascending=False)
    save('cell_groups',x.reset_index())
    assert np.all(d.data==1)
    means=(d@a['ref'])/d.getnnz(1)[:,None]
    site,flank=np.vsplit(means,2)
    shifts=pd.DataFrame((site-flank)*100,index=a['factors'],columns=a['classes'])
    save('reference_contrasts',shifts.rename_axis('factor').reset_index())
    print(x.index[:18].tolist())


def run():
    m,w,c,a,d=inputs()
    results=pd.read_table(OUT/'contrasts.tsv').query("scenario=='Binding regions'")
    v=pd.read_table(OUT/'factor_values.tsv').query("scenario=='Binding regions'")
    np.testing.assert_allclose(v.observed-v.expected,v.residual,atol=1e-7)
    assert not v.duplicated(['factor','unit']).any()
    references(a,d)
    transfer(v,results)
    spatial(m,w,c,a,d,results)

if __name__=='__main__':
    run()
