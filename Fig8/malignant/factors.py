"""Use measured site methylation in regions disjoint from the leukemia score panels."""
import numpy as np
import pandas as pd
from scipy.ndimage import maximum_filter1d
from scipy.stats import false_discovery_control as adjust, rankdata
from score import data, load, save, association, centered, MAIN
from contrasts import exact

def matrix(w,c,a,d):
    # Discard both marker panels plus 5 kb on each side, for all specimens.
    marks=load('markers')
    region=marks.chrom*300000 + marks.start//1000
    blocked=np.zeros(23*300000,dtype='uint8')
    blocked[region]=1
    ix=np.flatnonzero(maximum_filter1d(blocked,11)[a['sitekey']]==0)
    assert not np.isin(a['sitekey'][ix],region).any()
    sites=d[:len(a['factors']),ix]
    count,actual,baseline=[],[],[]
    for sample,weight in zip(c,w.values):
        n,k=sample[:2,ix]
        ok=n>0
        mat=sites[:,ok]
        support=np.asarray(mat.sum(axis=1)).ravel()
        observed=mat@(k[ok]/n[ok])
        expected=mat@(a['ref'][ix[ok]]@weight)
        count.append(support)
        actual.append(100*observed/np.maximum(1,support))
        baseline.append(100*expected/np.maximum(1,support))
    count=np.array(count).astype(int)
    keep=count.min(0)>=50
    save('support',pd.DataFrame(dict(factor=a['factors'],min_windows=count.min(0),eligible=keep,
             unique_sites=int((sites.getnnz(0)>0).sum()),excluded_windows=len(blocked[a['sitekey']])-len(ix))))
    return a['factors'][keep],count[:,keep],np.array(actual)[:,keep],np.array(baseline)[:,keep]

def run():
    m,w,c,a,d=data()
    factors,count,actual,pred=matrix(w,c,a,d)
    ref=load('profiles').query('gap==@MAIN')
    score=ref.loc[ref.diagnosis.eq(ref.axis.str.replace('B-',''))].set_index('unit').score
    m['score']=m.unit.map(score)
    annotated=m.reset_index(drop=True).drop(columns=['lib','aspirate'])
    tbl=annotated.loc[np.repeat(np.arange(len(m)),len(factors))].copy()
    tbl=tbl.assign(factor=np.tile(factors,len(m)),windows=count.ravel(),measured=actual.ravel(),
                   expected=pred.ravel(),residual=(actual-pred).ravel())
    save('methylation',tbl)
    rng=np.random.default_rng(432000)
    stats=[]
    for name in ('flow','score','subtype'):
        use=(m.study=='GSE280090')
        if name!='subtype':
            use &= m[name].notna()
        cases=m[use]
        group=(cases.diagnosis+'-'+cases.tissue).to_numpy()
        for source,mat in [('Measured',actual),('Residual',actual-pred)]:
            y=mat[use]
            if name=='subtype':
                effect,p,n=exact(cases,y)
                high=cases.diagnosis.eq('ALL').values
                rho=np.full(len(p),np.nan)
                mc=False
            else:
                x=cases[name].to_numpy()
                rho,p,n,mc=association(x,y,group,rng)
                # Slope per 50 units. The inference uses the continuous rank statistic.
                xc=centered(x,group)
                effect=50*(xc@y)/(xc@xc)
                high=x>=50 if name=='flow' else (cases.groupby('diagnosis').score.transform('median')<=cases.score).values
            row=pd.DataFrame(dict(test=name,signal=source,factor=factors,n_high=sum(high),n_low=sum(~high),
                   median_high=np.median(y[high],0),median_low=np.median(y[~high],0),effect_pp=effect,
                   rho=rho,p=p,permutations=n,monte_carlo=mc))
            stats.append(row)
    stats=pd.concat(stats,ignore_index=True)
    stats['q_family']=stats.groupby(['test','signal']).p.transform(lambda x:adjust(x.values))
    stats['q_all']=adjust(stats.p)
    save('factor_tests',stats)
    for (g,source),r in stats.groupby(['test','signal']):
        print(g,source, len(r), (r.q_family<.05).sum(),(r.q_all<.05).sum(),flush=True)
        print(r.nsmallest(4,'p')[['factor','effect_pp','rho','p','q_all']].round(5).to_string(index=False))
    print(stats.query("test=='flow' and signal=='Measured'").nlargest(6,'median_high')[['factor','n_high','median_high','median_low']])

if __name__=='__main__':
    run()
