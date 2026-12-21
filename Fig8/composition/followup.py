"""Secondary analyses. None is used to tune the primary screen."""
from itertools import product
from scipy.stats import false_discovery_control as bh
import numpy as np
import pandas as pd
from prepare import ROOT,F4,F7,INPUT,CACHE,OUT,STUDIES,YOUNG,keys,save
from predict import inputs
from contrasts import estimate

def sign_test(x,rng):
    x=np.asarray(x)
    if len(x)<=16:
        samples=np.asarray(list(product((-1,1),repeat=len(x))))
        plus=0
    else:
        samples=rng.choice([-1,1],size=(99999,len(x)))
        plus=1
    p=((abs(samples@x)>=abs(x.sum())-1.e-12).sum()+plus)/(len(samples)+plus)
    lo,hi=np.percentile(rng.choice(x,size=(20000,len(x))).mean(1),[2.5,97.5])
    return dict(n=len(x),improved=(x>0).sum(),mean=np.mean(x),low=lo,high=hi,p=p)

def specificity(a,site):
    # Zhou is independent of the blood model. Average CpGs shared across all
    # 12 states in a window before measuring between-state standard deviation.
    cells=pd.read_table(F7/'source_data/reference_cell_factors.tsv').query("domain=='blood'").subtype.unique()
    sc=F4/'single_cell'
    b=pd.read_table(sc/'inputs/array_markers.bed',header=None)
    z=keys(b[0].str[3:].astype(int).values,b[1].values)
    betas=np.stack([np.load(sc/f'cache/zhou_candidates/zhou_{x}.npz')['beta'] for x in cells],axis=1)
    assert betas.shape==(len(z),12)
    loc=pd.Index(a['sitekey']).get_indexer(z)
    keep=(loc>=0)&np.isfinite(betas).all(1)
    sums=np.zeros((len(site),12))
    np.add.at(sums,loc[keep],betas[keep])
    size=np.bincount(loc[keep],minlength=len(site))
    v=sums/np.maximum(size[:,None],1)
    picked=np.flatnonzero((size>0)&site)
    t=pd.DataFrame(dict(i=picked,mean=v[picked].mean(1),sd=v[picked].std(1),size=size[picked]))
    # Block by methylation level and probe density before ranking. Ties at the
    # bottom use only input order. No patient measurement enters the ranking.
    strata=t.groupby([np.minimum((t['mean']*10).astype(int),9),np.minimum(t['size'],3)])
    t['Q']=np.minimum(np.ceil(5*strata.sd.rank(method='first',pct=True)).astype(int),5)
    save('zhou_regions',t.groupby('Q').agg(bins=('i','size'),mean_beta=('mean','mean'),median_sd=('sd','median')).reset_index())
    q=np.zeros(len(site),int);q[picked]=t.Q
    return q

def sensitivity(m,f,x,a,d,rng):
    site=d[:len(a['factors'])].getnnz(0)>0
    q=specificity(a,site)
    rows=[]; tests=[]
    w=f.to_numpy()
    young=f.columns.isin(YOUNG)
    pooled=w.copy()
    for study in STUDIES:
        ids=m.study.eq(study)
        pooled[ids]=w[ids].mean(0)
    no_early=w.copy()
    no_early[:,young]=0
    no_early/=no_early.sum(1)[:,None]
    # Hold maturation mass at a single cohort mean, keeping each mature composition.
    fixed=pooled[:,young].sum(1)
    constant=no_early*(1-fixed[:,None])
    constant[:,young]=pooled[:,young]
    for i in range(len(m)):
        use=site&(x[i,0]>0)
        y=x[i,1,use]/x[i,0,use]
        pred=a['ref'][use]@np.stack([w[i],pooled[i],no_early[i],constant[i]]).T
        errors=np.square(pred-y[:,None])
        for level in range(6):
            ok=(q[use]==level) if level else np.ones(len(y),bool)
            assert ok.sum()>50
            own,avg,reduced,fixed_mse=errors[ok].mean(0)
            rows.append(dict(study=m.study.iloc[i],unit=m.unit.iloc[i],diagnosis=m.diagnosis.iloc[i],Q=level,bins=ok.sum(),
                 own=own,mean_mixture=avg,mature_only=reduced,fixed_precursors=fixed_mse,
                 gain=100*(1-own/avg),precursor_gain=100*(1-own/reduced),personal_precursor_gain=100*(1-own/fixed_mse)))
    res=pd.DataFrame(rows)
    save('specificity',res)
    for study,t in res.groupby('study'):
        allbins=t[t.Q==0]
        for test,vals in [('Own vs mean',allbins.gain),('Full vs mature',allbins.precursor_gain),
                ('Personal vs fixed precursor fractions',allbins.personal_precursor_gain),
                ('Top minus bottom fifth',t.loc[t.Q==5,'gain'].values-t.loc[t.Q==1,'gain'].values)]:
            tests.append(dict(study=study,test=test,**sign_test(vals,rng)))
    table=pd.DataFrame(tests)
    table['q']=bh(table.p)
    save('model_tests',table)
    print(table.round(5).to_string(index=False))
    print(res.groupby(['study','Q']).gain.mean().round(3))

def development(a,d,rng):
    site=d[:len(a['factors'])].getnnz(0)>0
    ref=a['alternative'].astype(float)
    names=a['classes']
    mature=ref[:,np.isin(names,['Monocyte','Neutrophil'])].mean(1)
    prec=ref[:,np.isin(names,['HSC/MPP','Myeloid progenitor'])].mean(1)
    axis=prec-mature
    sub=a['roles']=='leukemia_challenge'
    pairs=[]
    for g in np.unique(a['groups'][sub]):
        i=np.flatnonzero(sub&(a['groups']==g))
        if len(i)!=2:continue
        assert set(a['labels'][i])=={'LSC','BLAST'}
        y=a['mixtures'][i]
        ok=site&np.isfinite(axis)&np.isfinite(y).all(0)
        # An unbounded coordinate, 0 at mature myeloid and 1 at progenitor reference.
        scores=(y[:,ok]-mature[ok])@axis[ok]/np.sum(axis[ok]**2)
        pairs.append(dict(pair=len(pairs)+1,regions=int(ok.sum()),**dict(zip(a['labels'][i],scores))))
    p=pd.DataFrame(pairs);p['difference']=p.LSC-p.BLAST
    save('AML_pairs',p)
    test=sign_test(p.difference,rng)
    print('Paired AML',test)
    save('AML_paired_test',pd.DataFrame([test]))

def fixed_groups(obs,library):
    # Replicates vary only the fraction estimator. Target regions always stay at full depth.
    dataset=pd.read_table(ROOT/'Fig5/source_data/clinical_depth.tsv') if library==0 else pd.read_table(INPUT/'external_features.tsv')
    prefix='estimate_' if library==0 else 'EB50_'
    df=dataset[pd.to_numeric(dataset.depth,errors='coerce')==.03].copy()
    if library==0: df=df.rename(columns={'replicate':'draw'})
    w=np.stack([g.set_index('sample').loc[obs.index].filter(like=prefix).rename(columns=lambda c:c[len(prefix):])[list(obs)].values
                for _,g in df.groupby('draw')],axis=0)
    assert w.shape==(12,len(obs),17)
    np.testing.assert_allclose(w.sum(2),1,atol=1e-5)
    return w

def perturb(m,f,x,a,d):
    # Separate uncertainty from coverage, choice of estimator and reference.
    n=len(a['factors'])
    kept=pd.read_table(OUT/'factor_coverage.tsv').query('used').factor
    ci=pd.read_table(F4/'source_data/blood_model_update/patient_projections.tsv')
    rows=[]
    for num,study in enumerate(STUDIES):
        ind=np.flatnonzero(m.study==study)
        w=f.iloc[ind]
        mix=fixed_groups(w,num)
        names=[f'0.03x draw {j+1:02d}' for j in range(len(mix))]
        if num==0:
            for col in ['encoder_fraction','bayesian_fraction']:
                extra=ci.pivot(index='sample',columns='cell_type',values=col).loc[w.index,list(w)]
                mix=np.concatenate((mix,extra.values[None,:,:]))
                names.append(col)
        mix=np.concatenate((mix,w.to_numpy()[None,:,:]))
        names.append('full')
        allres=[]
        for j,i in enumerate(ind):
            ok=x[i,0]>0
            s=d[:,ok]
            actual=x[i,1,ok]/x[i,0,ok]
            diff=(s@np.column_stack([actual,a['ref'][ok]]))/np.maximum(1,s.getnnz(axis=1))[:,None]
            vals=diff[:n]-diff[n:]
            allres.append(100*(vals[:,0:1]-vals[:,1:]@mix[:,j,:].T))
        h=np.stack(allres)
        sub=m.iloc[ind]
        for mat in ['Explicit sources','Mixed as marrow']:
            if num==1 and mat=='Mixed as marrow':continue
            test=sub.copy()
            if mat=='Mixed as marrow':test['tissue']=test.tissue.replace('Mixed','BM')
            take=((test.tissue!='Mixed')&(test.diagnosis!='Control')).values
            one=h[take]
            v=estimate(test.iloc[np.flatnonzero(take)],one.reshape(len(one),-1))[0].reshape(n,-1)
            rows.extend(dict(study=study,rule=mat,method=name,factor=a['factors'][k],residual=v[k,j])
                    for k in np.flatnonzero(np.isin(a['factors'],kept)) for j,name in enumerate(names))
    df=pd.DataFrame(rows)
    save('fraction_sensitivity',df)
    print(df.query("factor=='EBF1'").groupby(['study','rule']).residual.agg(['min','median','max']))

def run():
    m,f,x,a,d=inputs()
    m['unit']=pd.read_table(OUT/'coverage.tsv').unit.values
    rng=np.random.default_rng(657)
    sensitivity(m,f,x,a,d,rng)
    development(a,d,rng)
    perturb(m,f,x,a,d)

if __name__=='__main__':run()
