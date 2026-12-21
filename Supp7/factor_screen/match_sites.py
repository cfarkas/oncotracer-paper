"""Match 200-bp motif neighborhoods without using methylation or diagnosis."""
import sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from numba import njit
from inputs import (coords, domain_map, inside, nearest, pool, PROOF, META, OUT8, OUT,
                    TMP, MODELS, ATLAS)

DESIGNS = ('Insulation Strong','GM12878 20 kb')
CASES = META.subtype.ne('Control').to_numpy()
TRACKS = ('All motifs','ENCODE')
def setup():
    global chroms, offsets, peaks, prefixes, grid, insulation, broad, ctcf
    grid = np.load(TMP/'grid.npy',mmap_mode='r')
    chroms = [np.load(TMP/f'chr{c}.npy',mmap_mode='r') for c in range(1,23)]
    offsets = np.pad(np.load(TMP/'ends.npy'),((0,0),(1,0)))
    # Read-only prefix tables are shared between processes.
    prefixes = [np.load(TMP/f'prefix_{j}.npy',mmap_mode='r') for j in META.index]
    with np.load(TMP/'peaks.npz') as store:
        peaks={name:(store[name][:,0],np.maximum.accumulate(store[name][:,1])) for name in store.files}
    _, b, ends=domain_map('Insulation')
    insulation=ends,b.strength.eq('Strong').to_numpy()
    domains, _, ends=domain_map('GM12878')
    broad=ends,domains
    a=pd.read_table(OUT8/'motifs.tsv.gz')
    ctcf=coords(a.loc[a.eligible,'chr'],a.loc[a.eligible,'mid'])

@njit
def choose(order,z):
    keep=np.zeros(len(z),np.bool_)
    free=np.ones(len(z),np.bool_)
    for i in order:
        if free[i]:
            keep[i]=True
            j=i-1
            while j>=0 and z[i]-z[j]<200:
                free[j]=False
                j-=1
            j=i+1
            while j<len(z) and z[j]-z[i]<200:
                free[j]=False
                j+=1
    return keep

@njit
def greedy(i,j,n):
    free=np.ones(n,np.bool_)
    use=np.zeros(len(i),np.bool_)
    for k in range(len(i)):
        if free[i[k]] and free[j[k]]:
            free[i[k]]=False
            free[j[k]]=False
            use[k]=True
    return use

def match(a,z,edge,far):
    # Same standardized calipers as boundaries.match. A constant covariate
    # (e.g. a motif with no core CpG) contributes no distance.
    raw=np.column_stack([a['CpGs'],a['GC']/200.,a['score']/100.,
                         np.log10(1+a['tss_bp'].astype('int64')),a['core_cpg']])
    sd=raw.std(axis=0)
    v=raw/np.where(sd==0,1,sd)
    strata=a['chr']*4 + (a['tss_bp']<=2000)*2 + a['island']
    result=[]
    groups=np.argsort(strata,kind='stable')
    for ii in np.split(groups,np.flatnonzero(np.diff(strata[groups]))+1):
        q=ii[edge[ii]]
        r=ii[far[ii]]
        if not len(q) or not len(r): continue
        ds,idx=cKDTree(v[r]).query(v[q],k=20,distance_upper_bound=1.25)
        i,j=np.where(np.isfinite(ds))
        l,m=q[i],r[idx[i,j]]
        accept=np.max(np.abs(v[l]-v[m]),axis=1)<=.85
        result.append((ds[i,j][accept],l[accept],m[accept]))
    if not result: return np.empty((0,2),int),np.nan
    ds,i,j=(np.concatenate(r) for r in zip(*result))
    order=np.lexsort((j,i,ds))
    take=order[greedy(i[order],j[order],len(a))]
    if not len(take): return np.empty((0,2),int),np.nan
    ij=np.column_stack([i[take],j[take]])
    diff=(v[ij[:,0]]-v[ij[:,1]]).mean(axis=0)
    assert (strata[ij[:,0]]==strata[ij[:,1]]).all() and len(np.unique(ij))==ij.size
    return ij,np.max(np.abs(diff))

def query(z):
    # The lower bound is inclusive and the upper bound is exclusive.
    l=grid.searchsorted(z-100)
    r=grid.searchsorted(z+100)
    return np.stack([p[r]-p[l] for p in prefixes])

def windows(k):
    return np.concatenate([arr[off[k]:off[k+1]] for arr,off in zip(chroms,offsets)])

def one(idx, exclude=False):
    started=time.monotonic()
    mod=MODELS.loc[idx]
    symbol=mod.tf.upper()
    a=windows(idx)
    z=coords(a['chr'],a['mid'])
    assert np.all(np.diff(z)>0)
    if exclude:
        use=abs(z-ctcf[nearest(z,ctcf)])>=200
        z,a=z[use],a[use]
    records=[]
    output={}
    for track in TRACKS:
        if track=='ENCODE':
            if symbol not in peaks: continue
            start,end=peaks[symbol]
            j=start.searchsorted(z,side='right')-1
            use=(j>=0)&(z<end[j])
            hits,p=a[use],z[use]
        else:
            hits,p=a,z
        keep=choose(np.argsort(-hits['score'],kind='stable'),p)
        t,p=hits[keep],p[keep]
        assert np.all(np.diff(p)>=200)
        for n,design in enumerate(DESIGNS):
            if n==0:
                cut,strong=insulation
                j=nearest(p,cut)
                dist=abs(p-cut[j])
                near=(dist<=5000)&strong[j]
                far=dist>=100000
            else:
                cut,domains=broad
                dist=abs(p-cut[nearest(p,cut)])
                near=dist<=20000
                far=(dist>=100000)&inside(p,domains)
            row=dict(matrix=mod.matrix,symbol=symbol,design=design,track=track,hits=int(mod.hits),
                     nonoverlap=len(p),near_sites=near.sum(),far_sites=far.sum(),
                     pairs=0,max_smd=np.nan,min_calls=np.nan,eligible=False)
            records.append(row)
            if not near.any() or not far.any(): continue
            ij,balance=match(t,p,near,far)
            row.update(pairs=len(ij),max_smd=balance)
            if len(ij)<=100: continue
            sites=p[ij]
            if mod.matrix=='MA0139.1' and track=='ENCODE':
                ref=pd.read_table(OUT8/'pairs.tsv').query('design==@design')
                np.testing.assert_array_equal(sites[:,0],coords(ref.chr,ref.edge_mid))
                np.testing.assert_array_equal(sites[:,1],coords(ref.chr,ref.interior_mid))
            counts=query(sites)
            totals=counts.sum(axis=1,dtype=np.int64)
            covered=counts[:,:,:,0]>0
            fraction=counts[:,:,:,1:]/np.maximum(counts[:,:,:,0,None],1)
            nsite=covered.sum(axis=1)
            means=fraction.sum(axis=1)/np.maximum(1,nsite[:,:,None])
            row.update(min_calls=totals[CASES,:,0].min(),min_study_calls=totals[META.study.eq('This Study'),:,0].min(),
                       min_public_calls=totals[META.study.eq('GSE280090'),:,0].min(),
                       eligible=bool(balance<=.10 and (totals[CASES,:,0]>=50).all()))
            if mod.matrix=='MA0139.1' and track=='ENCODE':
                ref=PROOF.query('reference==@design and weighting=="Calls" and mark=="5mC"').set_index('unit').loc[META.unit]
                np.testing.assert_array_equal(totals[:,:,0],ref[['n_boundary','n_interior']].to_numpy())
                np.testing.assert_allclose(100*totals[:,:,1]/totals[:,:,0],ref[['boundary','interior']].to_numpy())
            key=track[:1]+str(n)
            output[key+'sites']=sites
            output[key+'totals']=totals
            output[key+'equal']=means
            output[key+'nsite']=nsite
    path=TMP/(('independent_' if exclude else 'm_')+mod.matrix+'.npz')
    np.savez(path,**output)
    return records,time.monotonic()-started

def run(pilot=False):
    start=time.monotonic()
    setup()
    choose(np.arange(3),np.arange(3))
    greedy(np.array([0]),np.array([1]),2)
    ids=MODELS.query('hits>0').sort_values('hits',ascending=False).index.tolist()
    if pilot:
        ids=[30]+[i for i in ids[::32] if i!=30]
    records=[]
    with pool(16 if pilot else 42) as workers:
        import concurrent.futures
        jobs={workers.submit(one,i):i for i in ids}
        for j,f in enumerate(concurrent.futures.as_completed(jobs),1):
            try:
                rows,elapsed=f.result()
            except Exception as e:
                print('Failed:',jobs[f],MODELS.loc[jobs[f],'tf'],flush=True)
                raise
            records.extend(rows)
            if pilot or j%50==0 or j==len(ids):
                print(j,len(ids),MODELS.loc[jobs[f],'tf'],round(elapsed,2),round(time.monotonic()-start,1),flush=True)
    qc=pd.DataFrame(records).sort_values(['matrix','track','design'])
    print(qc.groupby(['track','design']).eligible.agg(['sum','size']),flush=True)
    qc.to_csv((TMP/'pilot.tsv') if pilot else (OUT/'eligibility.tsv'),sep='\t',index=False)
    if not pilot:
        assert set(qc.matrix)==set(MODELS[MODELS.hits>0].matrix)
        MODELS.assign(status=np.where(MODELS.hits>0,'screened','no hits')).to_csv(OUT/'models.tsv',sep='\t',index=False)

if __name__=='__main__':
    run('--pilot' in sys.argv)
