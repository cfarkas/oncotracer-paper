"""Observed and residual contrasts in reference binding bins minus flanks."""
from itertools import combinations
from math import comb, prod
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control as bh
from prepare import OUT, STUDIES, save

def estimate(m,y):
    """Average the within-material ALL minus AML contrasts with overlap weights."""
    label=m.diagnosis.eq('ALL').to_numpy().astype(float)
    w=label.copy()
    for ids in m.groupby(['study','tissue']).indices.values():
        w[ids]-=label[ids].mean()
    return w@y/(w@w),w

def exact(m,y):
    return binary_exact(m.diagnosis.eq('ALL').to_numpy(), m.groupby(['study','tissue']).indices.values(), y)

def binary_exact(label, strata, y):
    """Two-sided test of a group effect with fixed counts in each stratum.

    Centering the indicator removes stratum means. The denominator stays
    fixed for every assignment, so only the numerator needs to be enumerated.
    """
    strata=list(strata)
    w=label.astype(float)
    for ids in strata:
        w[ids]-=label[ids].mean()
    if not w.any():
        raise ValueError('No stratum contains both groups')
    effect=w@y/(w@w)
    parts=[]
    for ids in strata:
        k=int(label[ids].sum())
        if k==0 or k==len(ids):continue
        b=y[ids]-y[ids].mean(axis=0)
        if k>len(ids)/2:k,b=len(ids)-k,-b
        size=comb(len(ids),k)
        sets=np.fromiter(combinations(range(len(ids)),k),dtype=np.dtype(('i4',(k,))),count=size)
        parts.append((size,sets,b))
    parts.sort(key=lambda z:-z[0])
    total=prod(z[0] for z in parts)
    p=[]
    for j,t in enumerate(w@y):
        arr=[b[:,j][choices].sum(1) for _,choices,b in parts]
        top=np.sort(arr[0])
        remain=np.array([0.])
        for x in arr[1:]:
            remain=np.add.outer(remain,x).ravel()
        lim=abs(t)-1.e-9
        if lim<=0:
            p.append(1.)
            continue
        hits=np.searchsorted(top,-lim-remain,side='right')
        hits+=len(top)-np.searchsorted(top,lim-remain,side='left')
        p.append(hits.sum()/total)
    return effect,np.array(p),total

def contrast(screen,which,scenario):
    m=screen.drop_duplicates('unit').set_index('unit')[['study','tissue','diagnosis']]
    m=m[m.diagnosis!='Control']
    if which!='Combined':m=m[m.study.eq(which)]
    if scenario=='Assign mixed to marrow':
        m=m.replace({'tissue':{'Mixed':'BM'}})
    else:m=m[m.tissue!='Mixed']
    if scenario=='Marrow only':m=m[m.tissue=='BM']
    if scenario=='Peripheral blood only':m=m[m.tissue=='PB']
    d=screen.pivot(index='unit',columns='factor',values='observed').loc[m.index]
    e=screen.pivot(index='unit',columns='factor',values='expected').loc[m.index]
    Y=np.c_[d,d-e]
    if scenario in ['Binding regions','Assign mixed to marrow']:
        effects,p,n=exact(m,Y)
    else:
        effects,_=estimate(m,Y)
        p=np.full(len(effects),np.nan)
        n=0
    agg=pd.DataFrame(dict(study=which,scenario=scenario,n_all=(m.diagnosis=='ALL').sum(),
        n_aml=(m.diagnosis=='AML').sum(),assignments=n,contrast=np.repeat(['Observed','Residual'],len(d.columns)),
        factor=np.tile(d.columns,2),estimate=effects,p=p,q=bh(p) if n else p))
    if scenario=='Binding regions':
        rng=np.random.default_rng(43451)
        # Resample independent profiles within tissue and diagnosis. Singletons
        # cannot inform variance. Only show intervals for the public comparison.
        if which==STUDIES[1]:
            W=np.zeros((20000,len(m)))
            _,w=estimate(m,Y)
            for ix in m.groupby(['diagnosis','tissue']).indices.values():
                W[:,ix]=rng.multinomial(len(ix),np.ones(len(ix))/len(ix),len(W))*w[ix]
            agg['low'],agg['high']=np.percentile(W@Y/(w@w),[2.5,97.5],axis=0)
        drops=np.array([estimate(m.drop(index=m.index[i]),np.delete(Y,i,0))[0] for i in range(len(m))])
        agg['omit_min']=drops.min(0)
        agg['omit_max']=drops.max(0)
    return agg

def run():
    df=pd.read_table(OUT/'factor_values.tsv')
    main=df[df.scenario=='Binding regions']
    eligible=main.groupby('factor')[['site_bins','flank_bins']].min()
    eligible['used']=eligible.min(axis=1)>=50
    save('factor_coverage',eligible.reset_index())
    df=df[df.factor.isin(eligible.index[eligible.used])]
    main=df[df.scenario=='Binding regions']
    rows=[contrast(main,c,'Binding regions') for c in [*STUDIES,'Combined']]
    for c in (STUDIES[0],'Combined'):
        rows.append(contrast(main,c,'Assign mixed to marrow'))
    for c in STUDIES:
        for s in ['Marrow only','Peripheral blood only','One vote per call','Separate molecules']:
            if s=='Separate molecules' and c==STUDIES[1]:continue
            rows.append(contrast(df[df.scenario==s] if s in ['One vote per call','Separate molecules'] else main,c,s))
    r=pd.concat(rows,ignore_index=True)
    assert len(r)==len(r.drop_duplicates(['study','factor','scenario','contrast']))
    t=r[r.scenario.eq('Binding regions')]
    r.loc[t.index,'q_all_primary']=bh(t.p)
    save('contrasts',r)
    print(t.groupby(['study','contrast'])[['q','assignments']].apply(lambda g: (sum(g.q<.05),min(g.q),g.assignments.max())))
    print(t.query('study=="GSE280090" and contrast=="Residual"').nsmallest(8,'q')[['factor','estimate','q']])
    print(t.query('study=="Combined" and contrast=="Residual"').nsmallest(8,'q')[['factor','estimate','q']])

if __name__=='__main__':run()
