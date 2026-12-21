"""Measure non-marker regional methylation on exactly the support of each library."""
from pathlib import Path
import os, sys, json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.ndimage import maximum_filter1d

FIG=Path(__file__).resolve().parents[1]
ROOT=FIG.parent
F4=ROOT/'Fig4'
F7=ROOT/'Fig7'
INPUT=ROOT/'analyses/external_methylomes/results'
OUT=FIG/'composition/results'
CACHE=Path(os.environ.get('COMPOSITION_WORK',FIG/'work/composition'))
for p in ['Fig4/blood_strategies/scripts','Fig5/scripts','Fig7/scripts']:
    sys.path.insert(0,str(ROOT/p))
import core
from atlas import windows
from tf_common import META, positions, states
STRATEGY=F4/'blood_strategies'
BASE=STRATEGY/'run_20261128'
OBS=STRATEGY/'adult_bulk_vae/run_20261201/observations/final'
INDEX=F4/'blood_menet/refined_20261121/inputs/candidate_regions.tsv'
# Leave a gap between chromosome indices so that the marker buffer cannot cross a chromosome.
STEP=300000
N=23*STEP
PUBLIC=F7/'work/public/work'
YOUNG=['HSC/MPP','Lymphoid progenitor','Myeloid progenitor','Erythroid progenitor']
STUDIES=['This Study','GSE280090']

def save(name,frame):
    OUT.mkdir(parents=True,exist_ok=True)
    frame.to_csv(OUT/(name+'.tsv'),sep='\t',index=False,float_format='%.11g')

def libraries():
    a=META[META.domain.eq('blood')].set_index('sample')
    assert a.donor.nunique()==len(a)==16
    x=pd.read_table(F4/'source_data/blood_model_update/patient_projections.tsv')
    x=x.pivot(index='sample',columns='cell_type',values='consensus_fraction').loc[a.index]
    a=pd.DataFrame(dict(study=STUDIES[0],diagnosis=a.group,
         tissue=a.registry_specimen.map({'Peripheral blood':'PB','Bone marrow':'BM','Peripheral blood / bone marrow':'Mixed'})))
    y=pd.read_table(INPUT/'external_features.tsv').query("depth=='full'").set_index('sample').filter(like='EB50_')
    y.columns=y.columns.str[5:]
    b=pd.read_table(INPUT/'cohort.tsv').set_index('sample').loc[y.index]
    assert b.lineage.value_counts().to_dict()=={'B-ALL':11,'AML':25}
    b=pd.DataFrame(dict(study=STUDIES[1],diagnosis=b.lineage.replace({'B-ALL':'ALL'}),tissue=b.material))
    meta=pd.concat([a,b])
    fractions=pd.concat([x,y]).loc[meta.index]
    assert meta.index.is_unique and not meta.isna().any().any() and len(meta)==52
    assert fractions.min().min()>=0
    np.testing.assert_allclose(fractions.sum(1),1,atol=1e-5)
    return meta,fractions.div(fractions.sum(1),axis=0)

def keys(c,p):
    return c.astype('int32')*STEP+(p//1000).astype('int32')

def excluded():
    # Mask every 1 kb bin intersecting a UCSC segmental duplication.
    t=pd.read_table(ROOT/'Fig5/raw_data/regulatory/genomicSuperDups.txt.gz',header=None,
                    usecols=[1,2,3],names=['chrom','start','end'])
    t=t[t.chrom.str.fullmatch('chr([1-9]|1[0-9]|2[0-2])')]
    c=t.chrom.str[3:].astype(int).values
    diff=np.zeros(N+1,'i4')
    np.add.at(diff,keys(c,t.start.values),1)
    np.add.at(diff,keys(c,t.end.values-1)+1,-1)
    return np.cumsum(diff[:-1])>0

def regional_counts(sid):
    # Store all confident calls, pooled modifications and counts excluding marker-crossing molecules.
    if sid.startswith('GSM'):
        tab=np.memmap(PUBLIC/(sid+'.counts'),mode='r',dtype='<u2').reshape(-1,3)
        assert len(tab)==len(public_idx)
        vals=tab[public_keep].astype(np.int64)
        num=vals[:,1]+vals[:,2]
        den=vals[:,0]
        row=np.stack([np.bincount(public_idx[public_keep],weights=v,minlength=M) for v in [den,num]]*2)
    else:
        raw=positions(sid)
        observed_markers=np.zeros(int(raw['read'].max())+1,dtype=bool)
        chunks=range(0,len(raw),1500000)
        for j in chunks:
            part=raw[j:j+1500000]
            z=keys(part['chr'],part['pos'])
            observed_markers[part['read'][is_marker[z]]]=True
        row=np.zeros((4,M),'i8')
        for j in chunks:
            part=raw[j:j+1500000]
            flag=states(part)
            k=lookup[keys(part['chr'],part['pos'])]
            ok=(k>=0)&(flag>0)
            independent=ok&~observed_markers[part['read']]
            for i,use in enumerate((ok,ok&(flag>1),independent,independent&(flag>1))):
                row[i]+=np.bincount(k[use],minlength=M)
    assert (row[1]<=row[0]).all() and (row[3]<=row[2]).all() and (row[2]<=row[0]).all()
    return row.astype('i4')

def setup():
    global M,lookup,public_idx,public_keep,is_marker
    CACHE.mkdir(parents=True,exist_ok=True,mode=0o700)
    meta,f= libraries()
    ref=core.load_references()
    fit=core.eligible(ref)
    names=core.class_list(ref)
    assert list(f)==names
    features=pd.read_table(INDEX)
    assert np.array_equal(ref['features'],features.feature_id)
    z=keys(features.chrom.str[3:].astype(int).values,features.start.values)
    assert len(np.unique(z))==len(z) and ((features.end-features.start)==1000).all()
    s=core.ReferenceStats(ref,names,np.flatnonzero(fit))
    model=np.load(OBS/'panel.npz')
    ed=model['ix']
    np.testing.assert_allclose(s.A[ed],model['A'],equal_nan=True)
    tuning=core.load_json(BASE/'models/final/tuning.json')
    brm=core.reproducible_panel(s,core.load_patients(),tuning['BRM']['quota'])
    union=np.union1d(ed,brm)
    is_marker=np.zeros(N,bool)
    is_marker[z[union]]=True
    dup=excluded()
    usable=np.isfinite(s.A).all(1)&~dup[z]&~maximum_filter1d(is_marker.astype('u1'),size=11)[z].astype(bool)
    ix=np.flatnonzero(usable)
    M=len(ix)
    lookup=np.full(N,-1,'i4')
    lookup[z[ix]]=np.arange(M)
    assert (lookup[z[union]]<0).all()
    print('ED, BRM, union, retained bins',len(ed),len(brm),len(union),M,flush=True)
    atlas=pd.read_table(F7/'source_data/reference_cell_factors.tsv')
    factors=atlas.query("domain=='blood' and eligible").factor.unique()
    ids=pd.Index(pd.read_table(F7/'source_data/scri_pro_regions.tsv').factor)
    mapidx=ids.get_indexer(factors)
    assert mapidx.min()>=0 and len(mapidx)==157
    design=sparse.load_npz(F7/'work/reference.npz')[np.r_[mapidx,mapidx+len(ids)]][:,windows(features)[ix]].tocsr()
    assert not design[:157].multiply(design[157:]).nnz
    sparse.save_npz(CACHE/'tiles.npz',design)
    tests=np.isin(ref['role'],['external_sorted_test','unseen_donor_check','leukemia_challenge'])
    assert not set(ref['group'][tests]) & set(ref['group'][fit])
    # Exclude even the healthy comparators from the AML fraction study for the developmental check.
    other=np.flatnonzero(fit & (ref['study']!='GSE63409'))
    independent=core.ReferenceStats(ref,names,other).A[ix]
    np.savez(CACHE/'atlas.npz',classes=names,ref=s.A[ix],alternative=independent,ix=ix,chrom=z[ix]//STEP,
          factors=factors.astype(str),sitekey=z[ix],mixtures=ref['beta'][tests][:,ix],profile_ids=np.flatnonzero(tests),
          roles=ref['role'][tests],labels=ref['fine'][tests],groups=ref['group'][tests])
    save('states',pd.DataFrame([dict(state=c,profiles=int((fit&(ref['fine']==c)).sum()),
          studies=','.join(sorted(set(ref['study'][fit&(ref['fine']==c)]))),precursor=c in YOUNG) for c in names]))
    save('design',pd.DataFrame([dict(profiles=fit.sum(),groups=len(set(ref['group'][fit])),studies=len(set(ref['study'][fit])),
        candidate_bins=len(z),encoder=len(ed),bayesian=len(brm),marker_union=len(union),eligible_bins=M,
        factors=len(factors),binding_bins=(design[:157].getnnz(0)>0).sum(),flanking_bins=(design[157:].getnnz(0)>0).sum())]))
    grid=np.load(PUBLIC/'coordinate_grid.npy',mmap_mode='r')
    public_idx=lookup[keys(grid[:,0],grid[:,1])]
    public_keep=public_idx>=0
    with ProcessPoolExecutor(max_workers=8,mp_context=get_context('fork')) as pool:
        counts=np.array(list(pool.map(regional_counts,meta.index)))
    np.savez(CACHE/'counts.npz',counts=counts,samples=meta.index.to_numpy(str))
    print('Methylation count matrices',counts.shape,'positive bins',np.percentile((counts[:,0]>0).sum(1),[0,50,100]))

if __name__=='__main__':
    setup()
