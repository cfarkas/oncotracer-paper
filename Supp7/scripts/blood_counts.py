"""Measure methylation in leukemia Hi-C domains and on five aligned locus tracks.

Input count order is total, 5mC, 5hmC. A sample contributes one observation
per interval regardless of sequencing depth. Coordinates are GRCh38, half-open.
"""
from hashlib import sha256
import json
import sys

import numpy as np
import pandas as pd
from pyliftover import LiftOver

from features import (FIG, OUT8, RAW8, WORK, RAW, SAMPLES, coords, domain_map,
                      save, positions, states)
from public_inputs import CACHE

FILES = RAW8 / 'blood'
PUBLIC = 'GSE280090'
STUDY = 'This Study'
# Freeze the original five-region case-control family even when choosing new
# illustrations from the independent, genome-wide subtype results.
LOCI = {'RUNX1': (21, 33_600_000), 'PAX5': (9, 35_650_000),
        'HOXA9': (7, 25_750_000), 'SPI1': (11, 46_000_000),
        'CEBPA': (19, 31_900_000)}
MAPS = {**LOCI, 'EBF1':(5,157_350_000), 'ETS1':(11,127_400_000), 'KIT':(4,53_200_000)}
BIN = 50_000
N = 56


def sources(fetch=False):
    FILES.mkdir(exist_ok=True)
    for name, item in json.loads((FIG/'provenance/blood_sources.json').read_text()).items():
        path = FILES/name
        if fetch and not path.exists():
            import requests
            response = requests.get(item['url'], timeout=150)
            response.raise_for_status()
            assert sha256(response.content).hexdigest() == item['sha256']
            path.write_bytes(response.content)
        assert sha256(path.read_bytes()).hexdigest() == item['sha256'], name


def leukemia_map():
    """Retain each domain once. The published table repeats it for linked genes."""
    a = pd.read_excel(FILES/'4.xlsx', sheet_name='40 - deltaTADs', header=1,
                      usecols=['regions', 'AML', 'T-ALL', 'CD34'])
    assert a.groupby('regions').nunique().max().max() == 1
    a = a.drop_duplicates().reset_index(drop=True).rename(
        columns={'regions': 'hg19', 'T-ALL': 'T_ALL'})
    assert len(a) == 4537
    chain = LiftOver(str(FILES/'hg19ToHg38.over.chain.gz'))
    segments = []
    for loc in a.hg19:
        chrom, interval = loc.split(':')
        l, r = map(int, interval.split('-'))
        # Map both reported coordinates. Reject ambiguous, reversed or distorted spans.
        mapped = [chain.convert_coordinate(chrom, pos) for pos in (l, r)]
        status = 'ambiguous'
        lo = hi = None
        if all(len(m) == 1 and m[0][0] == chrom and m[0][2] == '+' for m in mapped):
            lo, hi = (m[0][1] for m in mapped)
            status = 'ok' if .95 <= (hi-lo)/(r-l) <= 1.05 else 'length'
        segments.append((int(chrom[3:]), lo, hi, status))
    a[['chr','start','end','mapping']] = pd.DataFrame(segments)
    a['tested_HiC'] = (a.AML > 0) & (a.T_ALL > 0)
    a['HiC_log2_T_ALL_AML'] = np.log2(a.T_ALL.where(a.tested_HiC) / a.AML.where(a.tested_HiC))
    save(a, 'leukemia_HiC')
    d = a[a.tested_HiC & a.mapping.eq('ok')].copy()
    d[['start','end']] = d[['start','end']].astype('int64')
    return d.sort_values(['chr','start','end']).reset_index(drop=True)


def profiles():
    s = SAMPLES[SAMPLES.group != 'CNS'].copy()
    assert s.donor.nunique() == len(s) == 16
    s = s.rename(columns={'material':'tissue','sample':'unit'}).assign(study=STUDY)
    a = pd.read_table(OUT8/'combined_units.tsv')
    a = a[(a.study==PUBLIC) & (a.endpoint=='Genome') & (a.mark=='5mC') &
          a.group.isin(['B-ALL','ETP-ALL','AML'])]
    assert a.unit.nunique() == len(a) == 37
    m = pd.concat([s, a], ignore_index=True)[['study','unit','tissue','group']]
    m['subtype'] = m.group.replace({'B-ALL':'ALL', 'ETP-ALL':'ALL'})
    return m


def summarize_local(code, cuts):
    # Bins on the union of all window edges allow overlapping domains. No
    # cytosine contributes twice within any one interval.
    counts = np.zeros((len(cuts)+1, 3), 'i8')
    reads = positions(code)
    for k in range(0, len(reads), 2_000_000):
        v = reads[k:k+2_000_000]
        st = states(v)
        ok = st > 0
        idx = cuts.searchsorted(coords(v['chr'][ok], v['pos'][ok]), side='right')
        counts += np.bincount(3*idx+st[ok]-1, minlength=counts.size).reshape(counts.shape)
    counts[:,0] = counts.sum(1)
    return counts[:-1].cumsum(0)


def summarize_public(code, ix):
    calls = np.memmap(CACHE/(code+'.counts'), mode='r', dtype='<u2').reshape(-1,3)
    assert len(calls) == 27_660_298
    # The public grid is sorted. Prefix sums give the same totals as a direct slice.
    return np.column_stack([np.r_[0,calls[:,j].cumsum(dtype='i8')][ix] for j in range(3)])


def count_all(m, d):
    frames = []
    for gene,(chrom,left) in LOCI.items():
        lo = left + BIN*np.arange(N)
        frames.append(pd.DataFrame(dict(chr=chrom, start=lo, end=lo+BIN, locus=gene)))
    bins = pd.concat(frames, ignore_index=True)
    # End zones are wholly inside their TAD. For short domains use disjoint halves.
    l, r = coords(d.chr, d.start), coords(d.chr, d.end)
    span = np.minimum(20_000, (r-l)//2)
    intervals = [(coords(bins.chr,bins.start), coords(bins.chr,bins.end)),
                 (l,r), (l,l+span), (r-span,r), (l+100_000,np.maximum(l+100_000,r-100_000))]
    cuts = np.unique(np.concatenate([x for pair in intervals for x in pair]))
    grid = np.load(CACHE/'coordinate_grid.npy',mmap_mode='r')
    z = coords(grid[:,0],grid[:,1])
    assert (np.diff(z)>0).all()
    ix = np.searchsorted(z,cuts)
    del z
    tracks, totals = [], []
    for i,row in m.iterrows():
        u = row.unit
        cumulative = summarize_local(u, cuts) if row.study==STUDY else summarize_public(u, ix)
        values = [cumulative[cuts.searchsorted(b)]-cumulative[cuts.searchsorted(a)]
                  for a,b in intervals]
        track, whole, lhs, rhs, interior = values
        assert (whole >= lhs+rhs+interior).all()
        for val in values:
            assert (val[:,0]>=val[:,1:].sum(1)).all() and (val>=0).all()
        tracks.append(bins.assign(unit=u,total=track[:,0],m=track[:,1],h=track[:,2]))
        totals.append(np.stack([whole,lhs+rhs,interior]))
        print('Measured profile', i+1, 'of', len(m), flush=True)
    counts = pd.concat(tracks,ignore_index=True).merge(m,on='unit',validate='many_to_one')
    for mark in ['m','h']:
        counts[mark+'_pct'] = 100*counts[mark]/counts.total.where(counts.total>=10)
    save(counts, 'blood_tracks')
    save(d,'blood_domains')
    save(m,'blood_profiles')
    np.savez_compressed(WORK/'blood_domains.npz', counts=np.array(totals),
                        units=m.unit.to_numpy(str), regions=d.hg19.to_numpy(str))


def reference():
    """Use the identical distance normalization as Figure S7 at PDGFRA."""
    names = pd.read_table(RAW/'refseq_tss.tsv')
    t,_,_ = domain_map('GM12878')
    cgi = pd.read_table(RAW/'cpgIslandExt.txt.gz', header=None, usecols=[1,2,3],
                        names=['chrom','start','end'])
    contacts, domains, genes, islands = [], [], [], []
    for locus,(chrom,lo) in MAPS.items():
        hi = lo + N*BIN
        path = RAW8/'gm1.json' if locus == 'RUNX1' else FILES/(locus+'.json')
        j = json.loads(path.read_text())
        assert j['x_chrom'] == j['y_chrom'] == f'chr{chrom}' and j['resolution']==25_000
        assert j['x_start']==j['y_start']==lo and j['x_end']==j['y_end']==hi
        raw = np.asarray(j['data'],float)
        assert raw.shape==(112,112) and np.array_equal(raw,raw.T)
        a = raw.reshape(N,2,N,2).sum(axis=(1,3))
        for k in range(1,N):
            v = a.diagonal(k)
            for i, count in enumerate(v):
                contacts.append((locus,chrom,lo+i*BIN,lo+(i+k)*BIN,int(count),
                                 v.mean(), np.log2((count+.5)/(v.mean()+.5))))
        domains.append(t[(t.chr==chrom)&(t.start<hi)&(t.end>lo)].assign(locus=locus))
        subset = names[(names.chrom==chrom)&(names.pos>=lo)&(names.pos<hi)].copy()
        subset['order'] = np.where(subset.strand=='+',subset.pos,-subset.pos)
        genes.append(subset.sort_values('order').drop_duplicates('gene').drop(
            columns='order').sort_values('pos').assign(locus=locus))
        islands.append(cgi[(cgi.chrom==f'chr{chrom}')&(cgi.start<hi)&(cgi.end>lo)].assign(locus=locus))
    save(pd.DataFrame(contacts,columns=['locus','chr','bin1','bin2','observed','expected','log2_OE']),
         'blood_contacts')
    for data,key in [(domains,'TADs'),(genes,'genes'),(islands,'islands')]:
        save(pd.concat(data, ignore_index=True), 'blood_'+key)


if __name__ == '__main__':
    sources('--fetch' in sys.argv)
    reference()
    count_all(profiles(), leukemia_map())
