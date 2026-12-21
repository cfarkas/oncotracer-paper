"""Prepare private query caches for the matched-motif screen. No new basecalling."""
from pathlib import Path
import os, sys, json, hashlib, gzip, time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent/'scripts'))
from features import (FIG, RAW8, OUT8, FASTA, RAW, CACHE, LENGTHS, OUT as TF, coords,
                      positions, states, bed, inside, nearest, domain_map, pysam)

PUBLIC = FIG.parent/'Fig7/work/public/work'
TMP = Path(os.environ['ALLTF_TMP'])
TMP.mkdir(parents=True, exist_ok=True, mode=0o700)
MODELS = pd.read_table(TF/'tf_reference.tsv').set_index('index')
PROOF = pd.read_table(FIG/'position_results/spatial_profiles.tsv')
META = PROOF.query("reference=='Insulation Strong' and weighting=='Calls' and mark=='5mC'")[
    ['study','unit','tissue','subtype']].reset_index(drop=True)
assert META.unit.nunique()==len(META)==53
PEAKS = RAW8/'encode.hg38.bed.gz'
ATLAS = np.dtype([('chr','u1'),('mid','i4'),('score','i4'),('CpGs','u1'),('GC','u1'),
                  ('core_cpg','u1'),('island','?'),('tss_bp','i4')])

def pool(n):
    return ProcessPoolExecutor(max_workers=n,mp_context=get_context('fork'))

def counts(idx):
    """One prefix array per participant. The first base of a CpG defines a window hit."""
    sid=META.unit[idx]
    size=len(grid)
    path=TMP/f'prefix_{idx}.npy'
    if path.exists():
        return
    if META.study[idx]=='This Study':
        raw=positions(sid)
        vals=np.zeros((size,3),dtype='uint32')
        for b in range(0,len(raw),3000000):
            a=raw[b:b+3000000]
            st=states(a)
            use=st>0
            x=coords(a['chr'][use],a['pos'][use])
            i=grid.searchsorted(x)
            assert np.array_equal(grid[i],x), sid
            np.add.at(vals,(i,st[use]-1),1)
        vals[:,0]=vals.sum(axis=1)
    else:
        vals=np.memmap(PUBLIC/f'{sid}.counts',dtype='<u2',mode='r').reshape(size,3)
    assert vals[:,0].sum()<2**32
    assert (vals[:,1].astype('uint32')+vals[:,2]<=vals[:,0]).all()
    save=path.with_suffix('.part')
    prefix=np.lib.format.open_memmap(save,mode='w+',dtype='uint32',shape=(size+1,3))
    prefix[0]=0
    np.cumsum(vals,axis=0,dtype='uint32',out=prefix[1:])
    del prefix
    save.replace(path)

def read_peaks():
    expected=json.loads((FIG/'provenance/public_sources.json').read_text())['encode.hg38.bed.gz']['sha256']
    with PEAKS.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==expected
    names=set(MODELS.tf.str.upper())
    peaks=pd.read_table(PEAKS,header=None,usecols=[0,1,2,3],names=['chr','start','end','symbol'],
                        dtype={'chr':'category','symbol':'category'},keep_default_na=False)
    is_auto=peaks.chr.isin([f'chr{c}' for c in range(1,23)])
    peaks=peaks.loc[is_auto & peaks.symbol.isin(names)]
    print('Names matching ENCODE:',peaks.symbol.nunique(),flush=True)
    arrays={}
    for k,t in peaks.groupby('symbol',observed=True):
        chrom=t.chr.astype(str).str[3:].astype('int32')
        intervals=np.column_stack((coords(chrom,t.start),coords(chrom,t.end)))
        arrays[k]=intervals[intervals[:,0].argsort()]
    np.savez(TMP/'peaks.npz',**arrays)

def cumulative(bits):
    p=np.empty(bits.size+1,dtype='i4')
    p[0]=0
    np.cumsum(bits,dtype='i4',out=p[1:])
    return p

def chrom(c):
    with pysam.FastaFile(FASTA) as ref:
        seq=np.frombuffer(ref.fetch('chr'+str(c)).upper().encode(),'u1')
    files=sorted((CACHE/'motifs').glob(f'{c}_*.npy'),key=lambda p:int(p.stem.split('_')[1]))
    raw=np.concatenate([np.load(p) for p in files])
    counts=np.bincount(raw['motif'],minlength=len(MODELS))
    widths=MODELS.width.to_numpy()[raw['motif']]
    mid=raw['start']+widths//2
    valid=(mid>=100)&(mid+100<=len(seq))
    # Apply the same local sequence and segmental-duplication exclusions to every matrix.
    valid &= ~inside(coords(c,mid),dups,100)
    raw=raw[valid]
    widths=widths[valid]
    mid=mid[valid]
    p=cumulative(seq==78)
    valid=(p[mid+100]==p[mid-100])
    del p
    p=cumulative((seq[:-1]==67)&(seq[1:]==71))
    cpg=p[mid+99]-p[mid-100]
    valid &= cpg>0
    core=p[raw['start']+widths-1]-p[raw['start']]
    del p
    rec=np.empty(valid.sum(),dtype=ATLAS)
    rec['chr']=c
    rec['mid']=mid[valid]
    rec['score']=raw['score'][valid]
    rec['core_cpg']=core[valid]
    rec['CpGs']=cpg[valid]
    p=cumulative((seq==67)|(seq==71))
    rec['GC']=p[rec['mid']+100]-p[rec['mid']-100]
    del p
    z=coords(c,rec['mid'])
    rec['island']=inside(z,islands)
    rec['tss_bp']=abs(z-starts[nearest(z,starts)])
    ids=raw['motif'][valid]
    order=np.argsort(ids,kind='stable')
    stop=np.cumsum(np.bincount(ids,minlength=len(MODELS)))
    np.save(TMP/f'chr{c}.npy',rec[order])
    return counts,stop

def init():
    global starts,islands,dups,grid
    t=pd.read_table(RAW/'refseq_tss.tsv')
    starts=np.unique(coords(t.chrom,t.pos))
    islands=bed(RAW/'cpgIslandExt.txt.gz',(1,2,3))
    dups=bed(RAW/'genomicSuperDups.txt.gz',(1,2,3))
    # Columns are autosome, GRCh38 coordinate and optional hg19 coordinate.
    ref=np.load(PUBLIC/'coordinate_grid.npy',mmap_mode='r')
    grid=coords(ref[:,0],ref[:,1])
    assert (np.diff(grid)>0).all()
    np.save(TMP/'grid.npy',grid)

if __name__=='__main__':
    start=time.monotonic()
    init()
    with pool(18) as seq, pool(14) as profiles:
        peaks=profiles.submit(read_peaks)
        reps=[profiles.submit(counts,i) for i in range(len(META))]
        tables=list(seq.map(chrom,range(1,23)))
        hits,ends=map(np.stack,zip(*tables))
        assert np.array_equal(hits.sum(axis=0),MODELS.hits)
        np.save(TMP/'ends.npy',ends)
        print('Autosomes ready', hits.sum(), 'hits', ends[:,-1].sum(),'eligible, seconds',time.monotonic()-start,flush=True)
        for i,a in enumerate(reps):
            a.result()
            if i%10==2: print('Profiles ready',i+1,time.monotonic()-start,flush=True)
        peaks.result()
    print('Indexed',len(META),'profiles in', round(time.monotonic()-start,1),'seconds.')
