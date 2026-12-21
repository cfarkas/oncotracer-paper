"""Call boundaries in primary leukemia Hi-C maps without using methylation labels.

Each hg19 contact map contributes one insulation profile. Tests for a diagnosis
effect keep the contact study fixed. The two B-ALL studies supply an independent
comparison of boundary positions, and never stand in for T-ALL.
"""
import json
import re
from itertools import combinations
from math import comb

import numpy as np
import pandas as pd
from pyliftover import LiftOver
from scipy.ndimage import maximum_filter1d
from scipy.signal import find_peaks

from blood_counts import FILES, FIG, WORK, save
from hic_ranges import BIN, RESULT
from measure import holm

B1='GSE222679'
B2='GSE243299'
MTAB='E-MTAB-13122'
SETS=[(B1,'B-ALL'),(B2,'B-ALL'),(B2,'Healthy BM'),(MTAB,'T-ALL'),(MTAB,'AML')]


def inventory():
    rows=[]
    for s in [MTAB,B1,B2]:
        suffix='' if s==MTAB else '_'+s
        info=json.loads((FIG/'provenance'/('hic_ranges'+suffix+'.json')).read_text())
        for item in info:
            name=item['url'].split('/')[-1][:-4]
            g=item.get('group','T-ALL' if 'TALL' in name else 'AML')
            rows.append(dict(series=s,group=g,profile=name,url=item['url']))
    d=pd.DataFrame(rows)
    assert d.profile.is_unique and [sum((d.series==s)&(d.group==g)) for s,g in SETS]==[12,20,11,4,5]
    d['donor'] = d.profile
    normal = d.group.eq('Healthy BM')
    # Ghebrechristos et al., Fig. 1A, assigns the 11 cell populations to
    # donors 001–003. The same suffix on leukemia samples is subtype-specific.
    for i in d.index[normal]:
        code = re.search(r'(00[1-3])_filtered$', d.loc[i,'profile']).group(1)
        d.loc[i,'donor'] = 'Healthy_' + code
    assert sorted(d.loc[normal].groupby('donor').size()) == [3,4,4]
    return d


def collapse_profiles(values, members):
    """Use the mean across sorted populations within each healthy donor.

    Require at least half of a donor's populations at a bin. Every patient in
    the leukemia series has a single map and contributes one profile.
    """
    arr = []
    for ids in members:
        if len(ids) == 1:
            arr.append(values[ids[0]])
        else:
            rows = values[ids]
            n = np.isfinite(rows).sum(0)
            arr.append(np.divide(np.nansum(rows,axis=0), n, out=np.full(len(n),np.nan),
                                 where=n>=np.ceil(len(rows)/2)))
    return np.array(arr)


def insulation(a,w=10):
    """At each 50 kb edge, contrast crossing and within-side contact density.

    Normalize by mean count at the same separation. Skip the main diagonal
    and immediately adjacent pixels. Mask windows bordering low-coverage bins.
    """
    size=len(a)
    idx=np.arange(w,size-w+1)
    coverage=a[:,2:2*w].sum(1).astype(float)
    for d in range(2,2*w):
        coverage[d:]+=a[:-d,d]
    good=coverage>=max(1,.2*np.median(coverage[coverage>0]))
    norm=np.zeros_like(a,dtype=float)
    for d in range(2,2*w):
        v=a[:-d,d]
        ref=good[:-d]&good[d:]
        norm[:-d,d]=(v+.5)/(v[ref].mean()+.5)
    def mean(cross=False):
        # j indexes the right-hand bin, so the cut lies between j-1 and j.
        di,dj=np.triu_indices(2*w,2)
        select=((di<w)&(dj>=w)) if cross else ((di<w)==(dj<w))
        return norm[idx[:,None]+di[select]-w,(dj-di)[select]].mean(1)
    score=np.full(size,np.nan)
    valid=np.convolve(good.astype(int),np.ones(2*w,dtype=int),'valid')==2*w
    score[idx[valid]]=np.log2(mean(True)/mean())[valid]
    return score


def minima(profile):
    # Do not call valleys terminating at an assembly gap or unmeasured window.
    out=np.zeros(len(profile),bool)
    starts=np.diff(np.r_[0,np.isfinite(profile).astype(int),0])
    for a,b in zip(np.where(starts==1)[0],np.where(starts==-1)[0]):
        peaks,_=find_peaks(-profile[a:b],distance=4,prominence=.25)
        out[a+peaks]=True
    return out


def separation(d,values,source):
    """Permutation test of multivariate mean insulation in the same experiment."""
    meta=d[d.series==source]
    sel=meta.index.to_numpy()
    x=values[sel]
    x=x[:,np.isfinite(x).all(0)]
    x=x-x.mean(0)
    gram=x@x.T
    # Compute the displayed axes before looking at the group labels.
    vals, vectors = np.linalg.eigh(gram)
    for j in (1, 2):
        d.loc[sel, f'PC{j}'] = vectors[:, -j] * np.sqrt(vals[-j])
        d.loc[sel, f'PC{j}_pct'] = 100 * vals[-j] / gram.trace()
    labels=meta.group.eq('T-ALL' if source==MTAB else 'B-ALL').to_numpy()
    k,n=labels.sum(),len(x)
    weights=labels/k-(~labels)/(n-k)
    obs=weights@gram@weights
    exact=comb(n,int(k))<=20000
    if exact:
        ix=np.array(list(combinations(range(n),k)))
    else:
        rng=np.random.default_rng(81219)
        ix=np.argsort(rng.random((19999,n)),axis=1)[:,:k]
    w=np.full((len(ix),n),-1/(n-k))
    w[np.arange(len(ix))[:,None],ix]=1/k
    null=np.sum((w@gram)*w,axis=1)
    p=((null>=obs-1e-10).sum()+int(not exact))/(len(ix)+int(not exact))
    return dict(series=source,first=meta.group[labels].iloc[0],second=meta.group[~labels].iloc[0],
                n1=k,n2=n-k,bins=x.shape[1],R2=obs*k*(n-k)/n/gram.trace(),
                assignments=len(null)+int(not exact),exact=exact,p=p)


def analyze():
    maps=inventory()
    save(maps, 'remap_cohorts')
    by_donor = maps.groupby(['series','group','donor'], sort=False)
    meta = by_donor.size().rename('maps').reset_index()
    members = [by_donor.indices[key] for key in meta[['series','group','donor']].itertuples(index=False, name=None)]
    assert len(meta)==44 and all(maps.donor.iloc[ids[0]]==meta.donor.iloc[i] for i,ids in enumerate(members))
    files=[np.load(RESULT/(name+'.npz')) for name in maps.profile]
    lift=LiftOver(str(FILES/'hg19ToHg38.over.chain.gz'))
    signals=[]
    edges=[]
    intervals=[]
    totals=np.zeros(len(meta),int)
    for chrom in range(1,23):
        samples=[x[str(chrom)] for x in files]
        assert len({x.shape for x in samples})==1
        x=collapse_profiles(np.array([insulation(a) for a in samples]), members)
        signals.append(x)
        calls=np.array([minima(a) for a in x])
        totals+=calls.sum(1)
        near=maximum_filter1d(calls.astype('i1'),3,axis=1,mode='constant')
        for study,group in SETS:
            use=(meta.series==study)&(meta.group==group)
            n=use.sum()
            ok=np.isfinite(x[use]).sum(0)>=np.ceil(.8*n)
            v=np.full(x.shape[1],np.nan)
            v[ok]=np.nanmedian(x[use][:,ok],axis=0)
            votes=near[use].sum(0)
            pick=np.flatnonzero(minima(v)&(votes>=np.ceil(n/2)))
            prev=None
            for j in pick:
                m=lift.convert_coordinate(f'chr{chrom}',int(j*BIN))
                if len(m)!=1 or m[0][0]!=f'chr{chrom}' or m[0][2]!='+':
                    prev=None
                    continue
                point=int(m[0][1])
                item=dict(series=study,group=group,chr=chrom)
                edges.append(dict(**item,hg19=j*BIN,pos=point,support=votes[j],n=n,log2_ratio=v[j]))
                if prev is not None:
                    i,start=prev
                    span=(j-i)*BIN
                    if (200000<=span<=2000000 and ok[i:j+1].all()
                        and .95*span<=point-start<=1.05*span):
                        intervals.append(dict(**item,start=start,end=point,left_hg19=i*BIN,right_hg19=j*BIN))
                prev=(j,point)
    for f in files:
        f.close()
    meta['valleys']=totals
    edges=pd.DataFrame(edges)
    dom=pd.DataFrame(intervals)
    save(edges,'remap_edges')
    save(dom,'remap_domains')
    tests=pd.DataFrame([separation(meta,np.hstack(signals),s) for s in (MTAB,B2)])
    tests['holm_p']=holm(tests.p.to_numpy())
    save(meta,'remap_hic_axes')
    save(tests,'remap_tests')
    print(tests.to_string(index=False))
    print('Domains',dom.groupby(['series','group']).size())
    print('Boundaries',edges.groupby(['series','group']).size())


if __name__=='__main__':
    analyze()
