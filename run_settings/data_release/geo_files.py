"""Stage only coded, processed ONT tables. This is a local build, with no transfer step."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
ARCHIVE=ROOT/'metadata/archive_preparation'
REVIEW=ARCHIVE/'ncbi_all'
GEO=ARCHIVE/'geo_submission'
TABLES=GEO/'processed'
FIELDS=['chrom','start','end','canonical','5mC','5hmC']


def digest(path,kind='sha256'):
    with path.open('rb') as src:
        return hashlib.file_digest(src,kind).hexdigest()


def inventory():
    lib=pd.read_table(REVIEW/'libraries_for_review.tsv')
    samples=pd.read_table(REVIEW/'specimens_for_review.tsv')
    files=pd.read_table(REVIEW/'processed_files.tsv')
    ont=lib[lib.platform=='ONT'].merge(samples,left_on='sample_id',right_on='SAMPLE_ID',validate='1:1')
    ont=ont.merge(files[files.data_type=='CpG_counts_1kb'],on='library_id',validate='1:1')
    assert len(ont)==27 and ont.library_id.str.fullmatch('L[0-9a-f]{14}').all()
    assert ont.library_id.is_unique and ont.file.eq(ont.library_id+'.cpg1kb.tsv.gz').all()
    assert ont.file.eq(ont.methylation).all() and ont.layout.eq('SINGLE').all()
    assert ont.model_evidence.eq('MinION Mk1D').all()
    return ont.sort_values('library_id')


def verify(path, entry, lengths):
    assert digest(path)==entry.sha256 and path.stat().st_size==entry.bytes
    last=-1
    n=0
    counts=np.zeros(3,dtype='i8')
    for t in pd.read_csv(path,sep='\t',chunksize=150000,dtype={k:'int64' for k in FIELDS[1:]}):
        assert t.columns.tolist()==FIELDS and t.chrom.str.fullmatch(r'chr([1-9]|1[0-9]|2[012])').all()
        assert not t.isna().any().any()
        start=t.start.to_numpy()
        assert np.all((start>=0)&(start%1000==0))
        ends=np.minimum(start+1000,t.chrom.map(lengths).to_numpy())
        assert np.all((t.end.to_numpy()==ends)&(ends>start))
        keys=t.chrom.str[3:].astype('int64').to_numpy()*300000000+start
        assert keys[0]>last and (np.diff(keys)>0).all()
        last=keys[-1]
        z=t[FIELDS[3:]].to_numpy()
        assert (z>=0).all() and (z.sum(axis=1)>=5).all()
        n+=len(t)
        counts+=z.sum(0)
    assert n==entry.rows and counts.sum()==entry.total and n>0
    return dict(rows=n,canonical=int(counts[0]),m=int(counts[1]),h=int(counts[2]))


def main():
    os.umask(0o077)
    GEO.mkdir(exist_ok=True)
    TABLES.mkdir(exist_ok=True)
    fai=Path((ARCHIVE/'reference.txt').read_text().strip()+'.fai')
    lengths={r.split('\t')[0]:int(r.split('\t')[1]) for r in fai.read_text().splitlines()}
    items=[]
    lib=inventory()
    with tempfile.TemporaryDirectory(dir=GEO) as td:
        for row in lib.itertuples():
            src=REVIEW/'measurements'/row.file
            assert src.resolve().is_relative_to(ARCHIVE.resolve())
            values=verify(src,row,lengths)
            # Recompress without storing source filenames, local paths or timestamps.
            tmp=Path(td)/row.file
            plain=hashlib.sha256()
            with gzip.open(src,'rb') as original, tmp.open('wb') as sink:
                with gzip.GzipFile(filename='',mode='wb',fileobj=sink,mtime=0,compresslevel=4) as out:
                    while block:=original.read(1<<20):
                        plain.update(block)
                        out.write(block)
            with gzip.open(tmp,'rb') as fp:
                assert hashlib.file_digest(fp,'sha256').digest()==plain.digest()
            assert tmp.read_bytes()[:4]==b'\x1f\x8b\x08\x00'
            items.append(dict(library=row.library_id,filename=row.file,material=row.material,
                              size=tmp.stat().st_size,md5=digest(tmp,'md5'),sha256=digest(tmp),
                              original_sha256=row.sha256,**values))
        assert not {p.name for p in TABLES.iterdir()}-set(lib.file)
        for r in items:
            (Path(td)/r['filename']).replace(TABLES/r['filename'])
    df=pd.DataFrame(items)
    df.to_csv(GEO/'private_validation.tsv',sep='\t',index=False)
    sums={k:int(df[k].sum())for k in ('size','rows','canonical','m','h')}
    sums['observations']=sums['canonical']+sums['m']+sums['h']
    assert sums['observations']==124654333 and sums['rows']==8240703
    qc=dict(ticket='26271424',libraries=len(df),acquisitions=int(lib.acquisitions.sum()),
            open_release='pending institutional review',transferred=0,**sums)
    (GEO/'validation.json').write_text(json.dumps(qc,indent=2)+'\n')
    print(qc)


if __name__=='__main__':
    main()
