"""Build the autosomal CTCF atlas and count confident ONT CpGs without double counting."""
import sys

import numpy as np
import pandas as pd
import pysam

from study_paths import FIG, RAW8, WORK, OUT8, STRIDE, MAPS, LOCI
sys.path.insert(0, str(FIG.parent / 'Fig5/scripts'))
from tf_common import CACHE, FASTA, LENGTHS, META, OUT, RAW, positions, states

# Half-open bins relative to the CTCF motif midpoint. The central bin covers the motif.
EDGES = np.array([-500, -300, -200, -100, -50, -25, -9, 10, 25, 50, 100, 200, 300, 500])
SAMPLES = META[['sample', 'donor', 'group', 'material', 'mean_depth_x']].copy()
SAMPLES['cohort'] = np.where(SAMPLES.group == 'CNS', 'CNS', 'Blood / marrow')


def save(df, name):
    df.to_csv(OUT8 / (name + '.tsv'), sep='\t', index=False, float_format='%.10g', na_rep='NA')


def bed(path, cols=(0, 1, 2)):
    a = pd.read_table(path, header=None, usecols=list(cols), comment='#')
    a.columns = ['chr', 'start', 'end', 'strength', 'score'][:len(cols)]
    a = a[a.chr.str.fullmatch(r'chr(?:[1-9]|1[0-9]|2[0-2])')].copy()
    a['chr'] = a.chr.str[3:].astype(int)
    assert (a.end > a.start).all() and (a.end <= LENGTHS[a.chr.to_numpy()-1]).all()
    return a.sort_values(['chr', 'start']).reset_index(drop=True)


def coords(c, x):
    return np.asarray(c, dtype='i8') * STRIDE + np.asarray(x, dtype='i8')


def inside(z, intervals, pad=0):
    starts = coords(intervals.chr, intervals.start) - pad
    ends = np.maximum.accumulate(coords(intervals.chr, intervals.end) + pad)
    i = np.searchsorted(starts, z, side='right') - 1
    return (i >= 0) & (z < ends[i])


def nearest(x, sorted_sites):
    # Assign midpoint ties to the smaller coordinate.
    assert np.all(np.diff(sorted_sites) > 0)
    return np.searchsorted((sorted_sites[1:] + sorted_sites[:-1]) // 2, x)


def domain_map(name):
    high_res = name == 'Insulation'
    t = bed(RAW8 / MAPS[name], tuple(range(5 if high_res else 3)))
    if high_res:
        b = t.assign(pos=(t.start + t.end) // 2)[['chr', 'pos', 'strength', 'score']].copy()
    else:
        b = t.melt(id_vars='chr', value_name='pos')[['chr', 'pos']].drop_duplicates()
    b = b[(b.pos >= 100_000) & (b.pos < LENGTHS[b.chr.to_numpy()-1] - 100_000)]
    b = b.sort_values(['chr', 'pos']).reset_index(drop=True)
    assert b.chr.nunique() == 22
    return t, b, coords(b.chr, b.pos)


def atlas():
    info = pd.read_table(OUT / 'tf_reference.tsv').query("matrix == 'MA0139.1'").iloc[0]
    assert info.width == 19 and info.tf == 'CTCF'
    hits = []
    for f in sorted((CACHE / 'motifs').glob('*.npy')):
        c = int(f.stem.split('_')[0])
        m = np.load(f, mmap_mode='r')
        h = pd.DataFrame(m[m['motif'] == info['index']])
        hits.append(h.assign(chr=c))
    a = pd.concat(hits, ignore_index=True).sort_values(['chr', 'start']).reset_index(drop=True)
    assert len(a) == info.hits
    a['mid'] = a.start + 9
    a['bits'] = a.score / 100.
    z = coords(a.chr, a.mid)
    assert (np.diff(z) > 0).all() and a.bits.min() >= info.threshold - .01
    a['ChIP'] = inside(z, bed(RAW8 / 'ENCODE_CTCF.hg38.bed'))
    a['dup'] = inside(z, bed(RAW / 'genomicSuperDups.txt.gz', (1, 2, 3)), 100)
    a['island'] = inside(z, bed(RAW / 'cpgIslandExt.txt.gz', (1, 2, 3)))
    tss = pd.read_table(RAW / 'refseq_tss.tsv')
    t = np.unique(coords(tss.chrom, tss.pos))
    a['tss_bp'] = abs(z - t[nearest(z, t)])
    a['promoter'] = a.tss_bp <= 2000
    with pysam.FastaFile(FASTA) as ref:
        seq = [ref.fetch(f'chr{c}', max(0, int(mid)-100), int(mid)+100).upper()
               for c, mid in zip(a.chr, a.mid)]
    a['CpGs'] = [s.count('CG') for s in seq]
    a['GC'] = [(s.count('C')+s.count('G'))/200 for s in seq]
    a['valid'] = [len(s) == 200 and 'N' not in s for s in seq]
    a['core_cpg'] = [s[91:110].count('CG') for s in seq]
    # Keep only the highest-scoring eligible motif in each overlapping neighborhood.
    keep = np.zeros(len(a), bool)
    eligible = a.ChIP & ~a.dup & a.valid & (a.CpGs > 0)
    idx = a[eligible].sort_values(['bits','chr','mid'], ascending=[False,True,True]).index
    blocked = np.zeros(len(a), bool)
    left, right = z.searchsorted(z-199), z.searchsorted(z+200)
    for i in idx:
        if not blocked[i]:
            keep[i] = True
            blocked[left[i]:right[i]] = True
    assert np.min(np.diff(z[keep])) >= 200
    a['eligible'] = keep
    a = a.drop(columns=['motif', 'score', 'start'])
    a.to_csv(OUT8/'motifs.tsv.gz', sep='\t', index=False, compression={'method':'gzip','mtime':0})
    print('Motifs, ChIP-supported, eligible:',len(a),a.ChIP.sum(),keep.sum(),flush=True)
    return a[keep].reset_index(drop=True)


def extract(a):
    z = coords(a.chr, a.mid)
    # Half-open windows assign an exactly equidistant cytosine to the right motif.
    split = (z[1:]+z[:-1]-1)//2
    bins = len(EDGES)-1
    counts = np.zeros((len(a), bins, 3), dtype='uint32')
    loci = np.zeros((len(SAMPLES),len(LOCI),56,3), dtype='int64')
    qc = []
    for j, sid in enumerate(SAMPLES['sample']):
        raw = positions(sid)
        counts.fill(0)
        n = 0
        for k in range(0,len(raw),2_000_000):
            d = raw[k:k+2_000_000]
            st = states(d)
            ok = st > 0
            x = coords(d['chr'][ok], d['pos'][ok])
            st = st[ok] - 1
            n += len(x)
            for r, (_, _, chrom, start, end) in enumerate(LOCI.values()):
                p = x - (chrom*STRIDE + start)
                use = (p >= 0) & (p < end-start)
                loci[j,r] += np.bincount(p[use]//50_000*3+st[use], minlength=168).reshape(-1,3)
            i = np.searchsorted(split,x)
            delta = x-z[i]
            use = (delta >= EDGES[0]) & (delta < EDGES[-1])
            b = np.searchsorted(EDGES, delta[use], side='right')-1
            np.add.at(counts, (i[use], b, st[use]), 1)
        assert counts.sum() <= n
        np.savez_compressed(WORK / f'{sid}.npz', counts=counts)
        qc.append(dict(sample=sid, all_calls=len(raw), confident=n, assigned_1kb=int(counts.sum())))
        print(sid,n,int(counts.sum()),flush=True)
    np.save(WORK / 'loci.npy',loci)
    save(SAMPLES.merge(pd.DataFrame(qc),on='sample'), 'libraries')


if __name__ == '__main__':
    WORK.mkdir(exist_ok=True)
    OUT8.mkdir(exist_ok=True)
    extract(atlas())
