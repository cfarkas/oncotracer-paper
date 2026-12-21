"""Summarize the 14 externally selected motifs once per person for Figure 5H."""
from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, vstack

from tf_intervals import pairs
from tf_scan import D, CHUNK
from tf_common import LENGTHS

BASE = Path(__file__).resolve().parents[1]
TABLE = BASE/'source_data'
RESULTS = BASE.parent/'analyses/regulatory_context/results'
META = BASE.parent/'analyses/clinical_associations/results'
PUBLIC = BASE.parent/'Fig7/work/public/work'


def public_values(subjects, matrices):
    # Rebuild just the 14 rows. Collapse overlapping intervals for each motif
    # and remove CpGs in centers from that motif's flanks, as in the full screen.
    ref = pd.read_table(TABLE/'tf_reference.tsv').set_index('matrix').loc[matrices]
    idx = np.full(1+pd.read_table(TABLE/'tf_reference.tsv')['index'].max(), -1)
    idx[ref['index']] = np.arange(len(ref))
    grid = np.load(PUBLIC/'coordinate_grid.npy', mmap_mode='r')
    counts = np.zeros((2*len(ref),len(subjects),3),dtype='i8')
    for c,n in enumerate(LENGTHS[:22],1):
        a,b = np.searchsorted(grid[:,0],[c,c+1])
        cg = grid[a:b,1]
        chunks=[]
        for start in range(0,int(n),CHUNK):
            v=np.load(D/f'{c}_{start}.npy',mmap_mode='r')
            chunks.append(v[idx[v['motif']]>=0])
        hits=np.concatenate(chunks)
        row=idx[hits['motif']]
        mid=hits['start']+ref.width.to_numpy()[row]//2

        def window(l,r):
            ids,j = pairs(cg,mid+l,mid+r-1)
            x = csr_matrix((np.ones(len(j),'i4'),(row[ids],j)),shape=(len(ref),len(cg)))
            x.data.fill(1)
            return x

        center=window(-100,100)
        flank=window(-1500,-1400)+window(1400,1500)
        flank.data.fill(1)
        design=vstack([center,flank-flank.multiply(center)],format='csr')
        for i,unit in enumerate(subjects):
            v=np.memmap(PUBLIC/(unit+'.counts'),mode='r',dtype='<u2').reshape(-1,3)
            counts[:,i] += design @ v[a:b].astype('i4')
    n,m,h=counts.transpose(2,1,0)
    assert n.min()>=20
    center,flank=np.split(100*(m+h)/n,2,axis=1)
    return center,flank


def derive():
    hits=pd.read_table(RESULTS/'motif_transfer.tsv')
    assert len(hits)==14 and (hits.q<.05).all()
    local=pd.read_table(TABLE/'tf_native.tsv')
    rows=[]
    for cohort,file,col in [('This Study','molecules','ALL_vs_AML'),
                            ('GSE280090','external_clinical','B_ALL_vs_AML')]:
        d=pd.read_table(META/(file+'.tsv')).dropna(subset=[col])
        if cohort=='This Study':
            def rate(region):
                v=100*(local[region+'_m']+local[region+'_h'])/local[region+'_n']
                return local.assign(value=v).pivot(index='sample',columns='matrix',values='value').loc[
                    d['sample'],hits.matrix].to_numpy()
            center,flank=rate('center'),rate('flank')
            expected=hits.local_difference
        else:
            center,flank=public_values(d['sample'],hits.matrix)
            expected=hits.difference
        y=center-flank
        lymph=d[col].eq(1).to_numpy()
        np.testing.assert_allclose(y[lymph].mean(0)-y[~lymph].mean(0),expected,atol=1e-7)
        x=pd.DataFrame(y,columns=hits.matrix.to_list())
        x.insert(0,'delta_pp',y.mean(1))
        x.insert(0,'flank_pct',flank.mean(1))
        x.insert(0,'center_pct',center.mean(1))
        x.insert(0,'group',np.where(lymph,'ALL' if cohort=='This Study' else 'B-ALL','AML'))
        x.insert(0,'unit',d['sample'].to_numpy())
        x.insert(0,'cohort',cohort)
        rows.append(x)
    out=pd.concat(rows,ignore_index=True)
    verify(out)
    out.to_csv(TABLE/'motif_patient_means.tsv',sep='\t',float_format='%.11g',index=False)
    print(out.groupby(['cohort','group']).delta_pp.agg(['size','mean','min','max']))


def exact_mean_test(values, first):
    """Count both tails of the fixed-size randomization distribution exactly.

    For a fixed group size, a difference in means is linear in the first
    group's sum. Pair half-sample sums by binary search to avoid materializing
    hundreds of millions of label assignments.
    """
    x = np.asarray(values, dtype=float)
    n, k = len(x), int(first.sum())
    observed = x[first].mean() - x[~first].mean()
    center = k * x.mean()
    radius = abs(observed) * k * (n-k) / n
    total = comb(n, k)
    if radius <= 1e-9:
        return observed, total, total

    def sums(v, size):
        return np.fromiter(map(sum, combinations(v, size)), dtype=float,
                           count=comb(len(v), size))

    a, b = np.array_split(x, 2)
    extreme = 0
    for i in range(max(0,k-len(b)), min(k,len(a))+1):
        left = sums(a,i)
        right = np.sort(sums(b,k-i))
        low = np.searchsorted(right, center-radius-left+1e-9, side="right")
        high = np.searchsorted(right, center+radius-left-1e-9, side="left")
        extreme += int((low + len(right) - high).sum())
    return observed, extreme, total


def contrast_tests(d):
    """Keep the discovery P value explicitly conditional on the 14 chosen motifs."""
    delta, p = verify(d)
    rows = []
    for cohort, group in [("GSE280090", "B-ALL"), ("This Study", "ALL")]:
        sub = d[d.cohort == cohort]
        assert set(sub.group) == {group, "AML"}
        drop = -sub.delta_pp.to_numpy()
        first = sub.group.eq(group).to_numpy()
        diff, extreme, total = exact_mean_test(drop, first)
        if cohort == "This Study":
            np.testing.assert_allclose([diff, extreme/total], [-delta, p])
        rows.append(dict(cohort=cohort, contrast=group+" minus AML",
                         first_n=first.sum(), AML_n=(~first).sum(),
                         first_drop_pp=drop[first].mean(), AML_drop_pp=drop[~first].mean(),
                         difference_pp=diff, extreme=extreme, assignments=total,
                         p=extreme/total, method="Two-sided exact permutation of participant labels",
                         interpretation="Nominal, motifs selected in this cohort"
                            if cohort=="GSE280090" else "Exploratory, motifs fixed externally"))
    return pd.DataFrame(rows)


def verify(data):
    cols=data.columns[6:]
    assert len(cols)==14 and len(data)==45 and data.unit.is_unique
    np.testing.assert_allclose(data.delta_pp,data.center_pct-data.flank_pct,atol=1e-7)
    np.testing.assert_allclose(data.delta_pp,data[cols].mean(1),atol=1e-7)
    local=data[data.cohort=='This Study']
    x=local.delta_pp.to_numpy()
    obs=x[local.group=='ALL'].mean()-x[local.group=='AML'].mean()
    null=[]
    for group in combinations(range(9),6):
        mask=np.isin(np.arange(9),group)
        null.append(x[mask].mean()-x[~mask].mean())
    p=np.mean(np.abs(null)>=abs(obs)-1e-9)
    original=pd.read_table(RESULTS/'motif_permutations.tsv').query('observed').iloc[0]
    np.testing.assert_allclose([obs,p],[-original.aligned_mean,original.p])
    return obs,p


if __name__=='__main__':
    derive()
