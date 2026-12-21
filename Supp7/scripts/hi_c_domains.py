"""Direct same-study comparison of TAD positions in GSE115896, independent of the ONT cohorts."""
from itertools import combinations
import gzip
import io
import json
import tarfile

import numpy as np
import pandas as pd

from features import FIG,RAW8,save,coords
from sources import digest
from measure import holm

BASE='https://ftp.ncbi.nlm.nih.gov/geo/series/GSE115nnn/GSE115896/'
URLS=['suppl/GSE115896_RAW.tar','soft/GSE115896_family.soft.gz']


def get():
    manifest={}
    for path in URLS:
        dest=RAW8/path.split('/')[-1]
        if not dest.exists():
            import requests
            r=requests.get(BASE+path,timeout=45)
            r.raise_for_status()
            dest.write_bytes(r.content)
        manifest[dest.name]=dict(url=BASE+path,sha256=digest(dest))
    record=FIG/'provenance/gse115896.json'
    if record.exists():assert json.loads(record.read_text())==manifest
    else:record.write_text(json.dumps(manifest,indent=2)+'\n')
    meta=gzip.open(RAW8/'GSE115896_family.soft.gz','rt').read().split('^SAMPLE = ')[1:]
    records,entries=[],[]
    with tarfile.open(RAW8/'GSE115896_RAW.tar') as archive:
        for f in archive:
            if not any(key in f.name for key in ['_T_cell_', '_TALL_', '_ETPALL_']):continue
            sid=f.name.split('_')[0]
            info=next(line for line in meta if line.startswith(sid))
            assert 'Genome_build: hg19' in info and 'bin-size 40kb' in info and 'Hi-C' in info
            g='Healthy' if '_T_cell_' in f.name else ('ETP-ALL' if '_ETPALL_' in f.name else 'T-ALL')
            diagnosis=next(line.split('disease state: ')[1] for line in info.splitlines()
                           if line.startswith('!Sample_characteristics_ch1 = disease state: '))
            assert diagnosis==('Healthy T cells' if g=='Healthy' else 'Primary T-ALL')
            frame=pd.read_table(io.BytesIO(gzip.decompress(archive.extractfile(f).read())),header=None,
                                names=['chrom','start','end'])
            df=frame[frame.chrom.str.fullmatch(r'chr([1-9]|1[0-9]|2[0-2])')].copy()
            df['chrom']=df.chrom.str[3:].astype(int)
            assert (df.end>df.start).all() and df.chrom.nunique()==22
            points=df.melt(id_vars='chrom',value_name='pos')[['chrom','pos']].drop_duplicates()
            # Remove terminal endpoints, which may simply mark the chromosome extent.
            points=points[(points.pos>0)&(points.pos<points.groupby('chrom').pos.transform('max'))]
            a=np.sort(coords(points.chrom,points.pos))
            entries.append(a)
            records.append(dict(sample=sid,group=g,domains=len(df),endpoints=len(a),
                                median_kb=float((df.end-df.start).median()/1000)))
    table=pd.DataFrame(records)
    assert table.group.value_counts().to_dict()=={'Healthy':3,'T-ALL':4,'ETP-ALL':4}
    save(table,'tad_cohort')
    return table,entries


def gap(x,y):
    i=y.searchsorted(x)
    return np.minimum(abs(x-y[np.maximum(0,i-1)]),abs(x-y[np.minimum(len(y)-1,i)]))


def agreement(masks,tolerance):
    a=np.eye(len(masks))
    for i,j in combinations(range(len(masks)),2):
        left,right=masks[i],masks[j]
        a[i,j]=a[j,i]=.5*((gap(left,right)<=tolerance).mean()+(gap(right,left)<=tolerance).mean())
    return 100*a


def statistic(a,control):
    case=np.setdiff1d(np.arange(len(a)),control)
    def within(idx):
        return a[np.ix_(idx,idx)][np.triu_indices(len(idx),1)].mean()
    w1,w2=within(control),within(case)
    across=a[np.ix_(control,case)].mean()
    return np.array([w1,w2,across,.5*(w1+w2)-across])


def run():
    table,sets=get()
    groups=table.group.to_numpy()
    control=np.flatnonzero(groups=='Healthy')
    assignments=list(combinations(range(len(table)),3))
    assert len(assignments)==165
    tests,results=[],[]
    for tol in (0,40000,80000):
        a=agreement(sets,tol)
        obs=statistic(a,control)
        null=np.vstack([statistic(a,list(ix)) for ix in assignments])
        p=(np.abs(null[:,3])>=abs(obs[3])-1e-10).mean()
        tests.append(dict(tolerance_kb=tol//1000,healthy=obs[0],leukemia=obs[1],between=obs[2],
                          separation=obs[3],allocations=len(null),p=p))
        for i,j in combinations(range(len(a)),2):
            results.append(dict(tolerance_kb=tol//1000,first=table['sample'].iloc[i],second=table['sample'].iloc[j],
                             group_1=groups[i],group_2=groups[j],agreement=a[i,j]))
    t=pd.DataFrame(tests)
    t['holm_p']=holm(t.p.to_numpy())
    save(t,'tad_tests')
    save(pd.DataFrame(results),'tad_pairs')
    print(t.round(4).to_string(index=False),flush=True)
    print(table.groupby('group')[['domains','endpoints','median_kb']].mean())
    # Keep the same number of randomly chosen endpoints per map to check count imbalances.
    rng=np.random.default_rng(115896)
    n=min(map(len,sets))
    draws=[]
    for i in range(100):
        a=agreement([np.sort(rng.choice(x,n,replace=False)) for x in sets],40000)
        draws.append(dict(draw=i,n=n,separation=statistic(a,control)[3]))
    save(pd.DataFrame(draws),'tad_subsampling')
    print('Equal-sized resamples',np.percentile([d['separation'] for d in draws],[2.5,50,97.5]))


if __name__=='__main__':
    run()
