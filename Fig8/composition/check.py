"""Recompute plotted summaries from the saved per-person tables before drawing."""
from pathlib import Path
from itertools import product,combinations
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control as adjust

OUT=Path(__file__).resolve().parent/'results'
def read(name):
    return pd.read_table(OUT/(name+'.tsv'))

def close(x,y):
    np.testing.assert_allclose(x,y,atol=1.e-8)

def verify():
    design=read('design').iloc[0]
    assert (design.marker_union,design.eligible_bins,design.binding_bins)==(9496,389109,296737)
    assert read('zhou_regions').bins.sum()==11795
    assert read('states').precursor.sum()==4 and read('states').profiles.sum()==247
    assert read('factor_coverage').used.sum()==147
    perf=read('prediction').query('primary')
    close(perf.q,adjust(perf.p))
    assert (perf.q<.0001).all()
    metrics=read('model_tests')
    close(metrics.q,adjust(metrics.p))
    patient=read('participants').query("scenario=='Binding regions' and permutation=='Across cohort'")
    assert patient.unit.is_unique and len(patient)==52
    for study,n in [('This Study',15),('GSE280090',29)]:
        d=patient.query('study==@study').set_index('unit')
        loss=read('loss_matrix').query('study==@study').pivot(index='recipient',columns='source',values='mse').loc[d.index,d.index]
        close(d.own,np.diag(loss))
        close(d.gain,loss.mean(axis=1)-d.own)
        assert (d.gain>0).sum()==n
        s=read('specificity').query('study==@study and Q==0').set_index('unit').loc[d.index]
        close(d.own,s.own)
        assert (s.mature_only>s.own).all()
        close(100*(1-d.own/d.common),s.gain)
    v=read('factor_values').query("scenario=='Binding regions' and diagnosis!='Control' and tissue!='Mixed'")
    close(v.observed-v.expected,v.residual)
    results=read('contrasts').query("scenario=='Binding regions'")
    close(results.q_all_primary,adjust(results.p))
    # Directly form means for every group. In the pooled model each source
    # and material pair has its own baseline and information weight.
    for study,d in results.groupby('study'):
        close(d.q,adjust(d.p))
        assert len(d)==294
        data=v if study=='Combined' else v[v.study==study]
        weights=[];differences=[]
        for _,group in data.groupby(['study','tissue']):
            na,nb=group.groupby('diagnosis').unit.nunique().loc[['ALL','AML']]
            weights.append(na*nb/(na+nb))
            means=group.groupby(['diagnosis','factor'])[['observed','residual']].mean()
            differences.append((means.loc['ALL']-means.loc['AML']).loc[sorted(d.factor.unique())].values)
        actual=np.average(differences,axis=0,weights=weights)
        close(actual,d.pivot(index='factor',columns='contrast',values='estimate').values)
    assert (results.query("study=='This Study'").q>=.05).all()
    public=results.query("study=='GSE280090' and q<.05")
    A,B=[set(public[public.contrast==c].factor) for c in ['Observed','Residual']]
    assert (len(A),len(B),len(A&B))==(24,11,8)
    r=read('transfer').iloc[0]
    assert (r.agree,r.assignments)==(9,9)
    # Independent enumeration of all nine local assignments for the example.
    m=v.query("study=='This Study' and factor=='EBF1'")
    obs=[]
    for _,g in m.groupby('tissue'):
        z=g.residual.values
        count=(g.diagnosis=='ALL').sum()
        obs.append([z[list(ix)].mean()-np.delete(z,ix).mean() for ix in combinations(range(len(z)),count)])
    draws=np.array(list(product(*obs))).mean(axis=1)
    e=results.query("study=='This Study' and contrast=='Residual' and factor=='EBF1'").iloc[0]
    close(e.p,np.mean(abs(draws)>=abs(e.estimate)-1.e-8))
    print('Verified 52 profiles, 882 primary contrasts, 9 local assignments and all plotted denominators.')

if __name__=='__main__':verify()
