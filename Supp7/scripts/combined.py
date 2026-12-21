"""Separate local, external and joint summaries. A profile, not a CpG, is the test unit."""
import json
import numpy as np
import pandas as pd
from scipy.stats import binomtest

from features import FIG, WORK, LOCI, RAW8, OUT8, SAMPLES, save
from measure import signed_rank, holm
from public_inputs import CACHE8, TARGETS
from sources import digest

PB='Blood / marrow'
THIS='This Study'
CANCER={'RUNX1':['GSE280090'],'PDGFRA':['GSE280038','GSE289246','EPI2ME']}
DESIGN={PB:'GM12878 20 kb','CNS':'Cortex 20 kb'}


def data(name):
    return pd.read_table(OUT8/(name+'.tsv'))


def stars(p):
    return '***' if p<.001 else '**' if p<.01 else '*' if p<.05 else 'ns'


def annotated():
    table=data('comparisons')
    persons=data('by_person').dropna()
    for i,row in table.iterrows():
        if row.primary:
            continue
        use=(persons.design==row.design)&(persons.method==row.method)&(persons.mark==row.mark)
        vals=persons.loc[use,'difference'].to_numpy()
        assert len(vals)==row.n and len(vals)<=16
        table.loc[i,'p']=signed_rank(vals)
    for cohort in (PB,'CNS'):
        mask=(table.cohort==cohort)&~table.primary
        table.loc[mask,'holm_p']=holm(table.loc[mask,'p'].to_numpy())
    table['family']=np.where(table.primary,'4 primary contrasts',table.cohort+' sensitivity tests')
    table['stars']=table.holm_p.apply(stars)
    save(table,'sensitivity_tests')


def extract():
    pairs=data('pairs')
    atlas=pd.read_table(OUT8/'motifs.tsv.gz')
    n=int(atlas.eligible.sum())
    raw=[]
    for study,cohort,code,unit,group,material,dual in [
       (THIS,r.cohort,r.sample,r.donor,r.group,r.material,True) for r in SAMPLES.itertuples()
    ]+[(r.study,r.cohort,r.code,r.code,r.group,r.tissue,r.assay=='dual') for r in data('public_inputs').itertuples()]:
        locus='RUNX1' if cohort==PB else 'PDGFRA'
        if study==THIS:
            z=np.load(WORK/(code+'.npz'))['counts'][:,3:10].sum(1,dtype='i8')
            z[:,0]=z.sum(1)
            regional=np.load(CACHE8/(code+'.npy'))
        else:
            val=np.load(CACHE8/(code+'.npz'))['counts']
            assert val.shape[0]==n+2
            z,regional=val[:n],val[n:]
        match=pairs[pairs.design==DESIGN[cohort]]
        motif=z[match[['edge','interior']].to_numpy()].sum(0)
        for endpoint,t,threshold in [('Genome',motif,50),('Locus',regional,20)]:
            ok=bool(t[:,0].min()>=threshold)
            if material=='Pericardial fluid':ok=False
            marks={'Modified':t[:,1:].sum(1)}
            if dual: marks.update({'5mC':t[:,1],'5hmC':t[:,2]})
            for mark,num in marks.items():
                rates=100.*num/np.maximum(1,t[:,0])
                raw.append(dict(study=study,cohort=cohort,locus=locus,profile=code,unit=unit,group=group,
                     tissue=material,endpoint=endpoint,mark=mark,threshold=threshold,
                     boundary_calls=t[0,0],inside_calls=t[1,0],modified_boundary=num[0],modified_inside=num[1],
                     boundary=rates[0] if ok else np.nan,interior=rates[1] if ok else np.nan,
                     difference=rates[0]-rates[1] if ok else np.nan,eligible=ok))
    raw=pd.DataFrame(raw)
    save(raw,'combined_counts')
    idx=['study','cohort','locus','unit','group','tissue','endpoint','mark']
    observations=raw[raw.eligible].groupby(idx,as_index=False)[['boundary','interior','difference']].mean()
    assert not observations.duplicated(['study','unit','endpoint','mark']).any()
    save(observations,'combined_units')
    return observations


def sign_test(values):
    x=values[values!=0]
    return binomtest(int((x<0).sum()),len(x)).pvalue if len(x) else 1.


def summarize(observations):
    rng=np.random.default_rng(8097)
    records=[]
    for (locus,endpoint,mark),a in observations.groupby(['locus','endpoint','mark']):
        patients=a[~a.group.isin(['Control','Older adults'])]
        own=patients[patients.study==THIS]
        ext=patients[patients.study.isin(CANCER[locus])]
        pieces={THIS:own}
        for study,d in ext.groupby('study'):
            pieces[study]=d
        if len(ext):
            pieces['Combined']=pd.concat([own,ext])
        if locus=='RUNX1':
            pieces['Controls']=a[a.group=='Control']
            if mark=='Modified':pieces['GSE304784']=a[a.study=='GSE304784']
        for setname,d in pieces.items():
            if len(d)<1:continue
            # The combined point weights every evaluable profile equally. Bootstrap within study.
            totals=np.zeros(20000)
            means=[]
            for _,group in d.groupby('study'):
                values=group.difference.to_numpy()
                means.append(values.mean())
                totals+=rng.choice(values,(20000,len(values))).sum(1)
            x=d.difference.to_numpy()
            l,h=np.percentile(totals/len(d),[2.5,97.5])
            records.append(dict(locus=locus,endpoint=endpoint,mark=mark,source=setname,
                       n=len(x),negative=int((x<0).sum()),difference=x.mean(),median=np.median(x),
                       equal_study_mean=np.mean(means),low=l,high=h,boundary=d.boundary.mean(),
                       interior=d.interior.mean(),p=sign_test(x) if len(x)>=3 else np.nan))
    tests=pd.DataFrame(records)
    valid=tests.p.notna()
    for endpoint in ['Genome','Locus']:
        take=valid&(tests.endpoint==endpoint)
        tests.loc[take,'holm_p']=holm(tests.loc[take,'p'].to_numpy())
        tests.loc[take,'family_n']=int(take.sum())
    tests['stars']=tests.holm_p.apply(lambda p:stars(p) if np.isfinite(p) else 'NA')
    save(tests,'extension_tests')
    print(tests[(tests.mark=='Modified') & tests.source.ne('GSE304784')][['locus','endpoint','source','n','negative','difference','holm_p']].round(4).to_string(index=False))
    return tests


def insulation(m,k):
    """Contrast contacts spanning the cut with equal-distance contacts immediately to either side."""
    dist=[]
    for step in range(1,6):
        idx=np.arange(k-step,k)
        between=m[idx,idx+step].sum()
        same=(m[idx-step,idx].sum()+m[idx+step,idx+2*step].sum())/2
        dist.append((step,int(between),same,np.log2((between+.5)/(same+.5))))
    return dist


def contacts():
    result,by_dist=[],[]
    refs=json.loads((FIG/'provenance/contact_comparators.json').read_text())
    for entry in refs:
        p=RAW8/'comparators'/entry['file']
        assert digest(p)==entry['sha256']
        j=json.loads(p.read_text())
        loc=entry['locus']
        start=LOCI[loc][3]
        k=round((TARGETS[loc]-start)/50000)
        assert 10<=k<=46 and j['x_start']==j['y_start']==start
        mat=np.array(j['data'])
        assert mat.shape==(56,56) and np.allclose(mat,mat.T)
        values=insulation(mat,k)
        for step,cross,same,ratio in values:
            by_dist.append(dict(locus=loc,name=entry['name'],separation_kb=step*50,cross=cross,within=same,log2_ratio=ratio))
        result.append(dict(**entry,reference_boundary=TARGETS[loc],cut=start+50000*k,
                           log2_ratio=np.mean([v[3]for v in values]),total_cross=sum(v[1]for v in values)))
    save(pd.DataFrame(result),'public_contacts')
    save(pd.DataFrame(by_dist),'contact_distances')
    print(pd.DataFrame(result).groupby(['locus','group']).log2_ratio.agg(['mean','size']).round(3))


if __name__=='__main__':
    annotated()
    summarize(extract())
    contacts()
