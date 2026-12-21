"""Frozen predictions. Entries in a row of the loss matrix share the same observed bins."""
from itertools import product,permutations
from math import factorial,prod
from scipy.stats import false_discovery_control as bh, rankdata
import numpy as np
import pandas as pd
from scipy import sparse
from prepare import (ROOT,F4,F7,BASE,OUT,CACHE,YOUNG,STUDIES,save,libraries)

def inputs():
    m,w=libraries()
    c=np.load(CACHE/'counts.npz')
    assert np.array_equal(c['samples'],m.index)
    a=dict(np.load(CACHE/'atlas.npz'))
    assert np.array_equal(a['classes'],w.columns)
    design=sparse.load_npz(CACHE/'tiles.npz').astype(float)
    return m,w,c['counts'],a,design

def test_orders(blocks,rng,mc=99999):
    groups=[np.flatnonzero(blocks==k) for k in np.unique(blocks)]
    n=prod(factorial(len(k)) for k in groups)
    if n<=200000:
        flat=np.concatenate(groups)
        cols=[np.array(list(permutations(k)),dtype='i2') for k in groups]
        perm=np.arange(n)
        ans=np.empty((n,len(flat)),dtype='i2')
        for k,part in zip(groups,cols):
            ans[:,k]=part[perm%len(part)]
            perm//=len(part)
        return ans,0
    ans=np.zeros((mc,len(blocks)),dtype='i2')
    for k in groups:
        ans[:,k]=k[np.argsort(rng.random((mc,len(k))),axis=1)]
    return ans,1

def boot_difference(loss,blocks,rng,iterations=20000):
    # Sample whole people, recomputing each stratum mean in the resample.
    # The target is the average over all assignments, including identity.
    res=np.zeros(iterations)
    for key in np.unique(blocks):
        ix=np.flatnonzero(blocks==key)
        a=loss[np.ix_(ix,ix)]
        k=len(a)
        if k<2: continue
        draw=rng.multinomial(k,np.full(k,1/k),size=iterations)
        res+=np.sum(draw*(draw@a),axis=1)/k-draw@a.diagonal()
    return np.percentile(res/len(loss),[2.5,97.5])

def variants(scores,obs,frac):
    # Algebraically identical to evaluating every reference mixture on each observed bin.
    gram=scores.T@scores/len(scores)
    a=scores.T@obs/len(scores)
    return np.sum((frac@gram)*frac,axis=1)-2*frac@a+np.mean(obs**2)

def summarize(m,loss,common,detail,name,scope,rng):
    blocks=(m.diagnosis+'_'+m.tissue).values if scope=='Within diagnosis and specimen' else np.zeros(len(m))
    base=np.array([loss[i,blocks==k].mean() for i,k in enumerate(blocks)])
    diagonal=loss.diagonal()
    obs=(base-diagonal).mean()
    order,add=test_orders(blocks,rng)
    null=base.mean()-loss[np.arange(len(m)),order].mean(1)
    # A two-sided test also detects cases where the individual's own fit is worse.
    p=((np.abs(null)>=abs(obs)-1e-12).sum()+add)/(len(null)+add)
    lo,hi=boot_difference(loss,blocks,rng)
    info=dict(study=m.study.iloc[0],scenario=name,permutation=scope,n=len(m),
              observed=diagonal.mean(),reassigned=base.mean(),gain=obs,low=lo,high=hi,p=p,
              assignments=len(null),exact=not add,own_better=int((base>diagonal+1e-12).sum()),
              common_mse=common.mean(),improvement_over_mean=common.mean()-diagonal.mean())
    detail.append(pd.DataFrame(dict(study=m.study.iloc[0],unit=m.unit,diagnosis=m.diagnosis,tissue=m.tissue,
          scenario=name,permutation=scope,own=diagonal,shuffled=base,common=common,gain=base-diagonal)).reset_index(drop=True))
    return info

def evaluate(m,f,counts,a,design):
    A=a['ref'].astype(float)
    n=len(a['factors'])
    site=design[:n].getnnz(0)>0
    flank=design[n:].getnnz(0)>0
    state_mask=np.isin(a['classes'],YOUNG)
    results,details,profiles,matrices=[],[],[],[]
    rng=np.random.default_rng(20261220)
    for study in STUDIES:
        ind=np.flatnonzero(m.study==study)
        pop=m.iloc[ind]
        w=f.iloc[ind].values
        mature=w.copy()
        mature[:,state_mask]=0
        mature/=mature.sum(axis=1,keepdims=True)
        options=[('Binding regions',site,0),('Flanks',flank,0),('Mature only',site,0),
                 ('One vote per call',site,0),('Exclude top 1% by depth',site,0)]
        if study==STUDIES[0]: options.append(('Separate molecules',site,2))
        for name,mask,offset in options:
            loss,common=[],[]
            # Compare each donor to all mixtures from the same cohort.
            W=mature if name=='Mature only' else w
            for j,i in enumerate(ind):
                den,num=counts[i,offset:offset+2]
                use=mask&(den>0)
                if name=='Exclude top 1% by depth':
                    use &= den<=np.quantile(den[use],.99)
                x=A[use]
                y=num[use]/den[use]
                if name=='One vote per call':
                    b=np.sqrt(den[use]/den[use].mean())
                    x=x*b[:,None]
                    y=y*b
                pred=variants(x,y,np.vstack([W,W.mean(axis=0)]))
                loss.append(pred[:-1])
                common.append(pred[-1])
                if name in ['Binding regions','Separate molecules','One vote per call']:
                    sel=np.flatnonzero(den>0)
                    actual=num[sel]/den[sel]
                    ref=A[sel]@w[j]
                    k=den[sel] if name=='One vote per call' else np.ones(len(sel))
                    X=design[:,sel]
                    support=(X@np.ones(len(sel))).astype(int)
                    values=100*(X@(np.stack([actual,ref],axis=1)*k[:,None]))/np.maximum(X@k,1)[:,None]
                    obs,model=(values[:n]-values[n:]).T
                    profiles.append(pd.DataFrame(dict(scenario=name,unit=m.unit.iloc[i],study=study,diagnosis=m.diagnosis.iloc[i],tissue=m.tissue.iloc[i],
                        factor=a['factors'],site_bins=support[:n],flank_bins=support[n:],observed=obs,expected=model,
                        residual=obs-model,site_observed=values[:n,0],site_expected=values[:n,1],
                        flank_observed=values[n:,0],flank_expected=values[n:,1])))
            matrix=np.array(loss)
            if name=='Binding regions':
                matrices.append(pd.DataFrame(dict(study=study,recipient=np.repeat(pop.unit.values,len(ind)),
                            source=np.tile(pop.unit.values,len(ind)),mse=matrix.ravel())))
                # Independent direct evaluation of the first profile in each cohort.
                i=ind[0];den,num=counts[i,:2];use=site&(den>0)
                check=np.mean((num[use]/den[use]-A[use]@W[0])**2)
                np.testing.assert_allclose(check,matrix[0,0],atol=1e-12)
            for scope in ['Across cohort','Within diagnosis and specimen']:
                r=summarize(pop,matrix,np.array(common),details,name,scope,rng)
                results.append(r)
                if name=='Binding regions':print(study,scope,r['gain'],r['p'],flush=True)
    scores=pd.DataFrame(results)
    scores['primary']=scores.scenario.eq('Binding regions')
    for _,g in scores.groupby('primary'):
        scores.loc[g.index,'q']=bh(g.p)
    save('prediction',scores)
    save('loss_matrix',pd.concat(matrices))
    save('participants',pd.concat(details))
    save('factor_values',pd.concat(profiles))

def benchmark(a,design):
    # The methylation target uses the sorted profiles underlying each synthetic
    # mixture. Neither the fractions nor any held-out beta values enter the atlas.
    records=[]
    for study in ['GSE184269_unseen_donors','GSE35069_independent_study']:
        z=np.load(BASE/f'predictions/final__{study}__read.npz')
        known=z['y'].astype(float)
        est=.5*(z['pred_encoder_decoder']+z['pred_BRM'])
        assert np.array_equal(a['classes'],z['classes'])
        np.testing.assert_allclose(est.sum(1),1,atol=1e-5)
        p=z['profiles']
        ids=np.unique(p[p>=0])
        rows=pd.Index(a['profile_ids']).get_indexer(ids)
        assert (rows>=0).all()
        profile=a['mixtures'][rows]
        active=(design[:len(a['factors'])].getnnz(0)>0)&np.isfinite(profile).all(0)
        ref=a['ref'][active]
        W=np.zeros((len(known),len(ids)))
        i,j=np.where(known>0)
        assert (p[i,j]>=0).all()
        col=np.searchsorted(ids,p[i,j])
        assert (a['labels'][rows[col]]==a['classes'][j]).all()
        W[i,col]=known[i,j]
        B=np.vstack([ref.T,profile[:,active]]).astype(float)
        H=B@B.T/active.sum()
        base=np.broadcast_to(est.mean(0),est.shape)
        for method,weight in [('Mean mixture',base),('EB50',est),('Known mixture',known)]:
            coeff=np.c_[weight,-W]
            mse=np.sum((coeff@H)*coeff,1)
            records.append(pd.DataFrame(dict(study=study.split('_')[0],method=method,mixture=np.arange(len(W))+1,
                 coverage=z['mask'],types=(known>0).sum(1),bins=active.sum(),mse=mse,rmse_pp=100*np.sqrt(mse))))
    df=pd.concat(records)
    save('mixtures',df)
    print(df.groupby(['study','method']).rmse_pp.mean())

def run():
    m,f,c,a,d=inputs()
    m['unit']=[('L' if i<16 else 'P')+str(i+1 if i<16 else i-15).zfill(2) for i in range(len(m))]
    obs=d[:len(a['factors'])].getnnz(0)>0
    audit=m.assign(covered_bins=(c[:,0,obs]>0).sum(1),calls=c[:,0,obs].sum(1),precursor_pct=f[YOUNG].sum(1)*100)
    save('coverage',audit.reset_index(drop=True))
    benchmark(a,d)
    evaluate(m,f,c,a,d)

if __name__=='__main__':run()
