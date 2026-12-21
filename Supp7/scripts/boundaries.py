"""Quantify the organization of reference motifs, then select sites blind to ONT data."""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from features import OUT8, MAPS, coords, inside, domain_map, nearest, save

COVARIATES = ['CpGs', 'GC', 'bits', 'log_tss', 'core_cpg']
EXACT = ['chr', 'promoter', 'island']
PRIMARY = {'GM12878':'Blood / marrow', 'Cortex':'CNS'}
OTHER = {'GM12878':'Spleen', 'Cortex':'Hippocampus'}


def flank_pairs(z, strand, targets, size=20_000):
    """Select one supported motif on each side. Coordinates exactly at a target are skipped."""
    left = np.searchsorted(z, targets, 'left')-1
    right = np.searchsorted(z, targets, 'right')
    use = (left >= 0) & (right < len(z))
    l, r, b = left[use], right[use], targets[use]
    close = (b-z[l] <= size) & (z[r]-b <= size)
    x, y = strand[l[close]], strand[r[close]]
    return dict(targets=len(targets), with_pair=len(x), outward=int(((x==-1)&(y==1)).sum()),
                inward=int(((x==1)&(y==-1)).sum()), same=int((x==y).sum()))


def architecture(a):
    z = coords(a.chr,a.mid)
    ok = (a.valid & ~a.dup).to_numpy()
    supported = ok & a.ChIP.to_numpy()
    dist, turns, summary = [], [], []
    for name in MAPS:
        t, b, ends = domain_map(name)
        idx = nearest(z,ends)
        off = z - ends[idx]
        assert (abs(off) < 300_000_000).all()
        summary.append(dict(reference=name, intervals=len(t), endpoints=len(ends),
                            near_motifs=int((ok & (abs(off)<=20000)).sum()),
                            near_supported=int((supported & (abs(off)<=20000)).sum())))
        partitions = [('All', np.ones(len(a),bool))]
        if name == 'Insulation':
            partitions += [(s, b.strength.to_numpy()[idx]==s) for s in ['Strong','Weak']]
        for label, subset in partitions:
            for start in range(-200_000,200_000,10_000):
                q = subset & ok & (off >= start) & (off < start+10_000)
                count = int(q.sum())
                count_chip = int((q & supported).sum())
                dist.append(dict(reference=name,strength=label,mid_kb=(start+5000)/1000,
                                 motifs=count, supported=count_chip, percent=100*count_chip/count))
        if name != 'Insulation':
            mid = coords(t.chr,(t.start+t.end)//2)
            mid = mid[abs(mid-ends[nearest(mid, ends)])>=100_000]
            for typ,targets in [('Boundary', ends),('Midpoint',mid)]:
                d = flank_pairs(z[supported],a.strand.to_numpy()[supported],targets)
                turns.append(dict(reference=name, location=typ, **d))
    save(pd.DataFrame(summary),'reference_maps')
    save(pd.DataFrame(dist),'distance')
    save(pd.DataFrame(turns),'orientation')


def match(a, edge, interior, same_domain=False):
    """One-to-one, without replacement. Use a fixed caliper on each continuous feature."""
    assert not (edge & interior).any()
    raw = a[COVARIATES].to_numpy()
    sd = raw.std(axis=0)
    v = raw/sd
    candidates = []
    strata = EXACT + (['domain_id'] if same_domain else [])
    for _, indices in a.groupby(strata).indices.items():
        pool = indices[interior[indices]]
        query = indices[edge[indices]]
        if not len(pool) or not len(query):
            continue
        tree = cKDTree(v[pool])
        ds, j = tree.query(v[query], k=20, distance_upper_bound=1.25)
        i, k = np.where(np.isfinite(ds))
        ix, iy = query[i], pool[j[i,k]]
        ok = np.abs(v[ix]-v[iy]).max(axis=1) <= .85
        candidates.extend(zip(ds[i,k][ok], ix[ok], iy[ok]))
    taken = set()
    pairs = []
    for distance,i,j in sorted(candidates):
        if i in taken or j in taken:
            continue
        pairs.append((i,j,distance))
        taken.update((i,j))
    p = pd.DataFrame(pairs, columns=['edge','interior','distance'])
    i, j = p.edge.to_numpy(), p.interior.to_numpy()
    assert len(i)>100 and len(taken)==2*len(i)
    assert (a[strata].to_numpy()[i]==a[strata].to_numpy()[j]).all()
    diff = (raw[i]-raw[j])/sd
    qc = pd.DataFrame(dict(variable=COVARIATES, unmatched=(v[edge].mean(0)-v[interior].mean(0)),
                           matched=diff.mean(0), boundary=raw[i].mean(0), interior=raw[j].mean(0)))
    return p, qc


def design(a):
    a['log_tss'] = np.log10(1+a.tss_bp)
    z = coords(a.chr,a.mid)
    tables, balance, details = [], [], []
    for name in MAPS:
        t,b,ends = domain_map(name)
        idx = nearest(z,ends)
        d = abs(z-ends[idx])
        region = inside(z,t) if name != 'Insulation' else np.ones(len(a),bool)
        interior = (d>=100_000) & region
        choices = [('20 kb',20_000), ('40 kb',40_000)] if name in PRIMARY else [('20 kb',20_000)]
        if name in PRIMARY:
            # Restrict one comparison to pairs inside the very same called domain.
            a['domain_id'] = np.searchsorted(coords(t.chr,t.start),z,side='right')-1
            mid = coords(t.chr,(t.start+t.end)//2)
            gap_mid = abs(z-mid[nearest(z,mid)])
            choices += [('Same TAD',20000), ('Midpoint',20000)]
        if name == 'Insulation':
            choices = [('Strong',5000),('Weak',5000)]
        for label, cutoff in choices:
            edge = d <= cutoff
            if name == 'Insulation':
                edge &= b.strength.to_numpy()[idx] == label
            candidates, distances = interior, d
            if label == 'Same TAD':
                edge &= region
            if label == 'Midpoint':
                edge = interior & (gap_mid <= cutoff)
                candidates = interior & (gap_mid >= 100_000)
                distances = gap_mid
            key = name + ' ' + label
            p,qc = match(a,edge,candidates,label == 'Same TAD')
            p['gap_edge_bp'] = distances[p.edge]
            p['gap_inside_bp'] = d[p.interior]
            p['endpoint'] = b.pos.to_numpy()[idx[p.edge]]
            if label=='Midpoint':
                p['endpoint'] = mid[nearest(z[p.edge],mid)] % 300_000_000
            p['chr'] = a.chr.to_numpy()[p.edge]
            for k in ('edge','interior'):
                p[k+'_mid'] = a.mid.to_numpy()[p[k]]
            assert p.gap_edge_bp.max() <= cutoff and p.gap_inside_bp.min() >= 100000
            tables.append(p.assign(design=key))
            balance.append(qc.assign(design=key))
            details.append(dict(design=key, reference=name, window_bp=cutoff,
                                eligible_edge=int(edge.sum()), eligible_distant=int(candidates.sum()),
                                n_pairs=len(p), endpoints=len(p[['chr','endpoint']].drop_duplicates()),
                                max_abs_SMD=qc.matched.abs().max()))
            print(key,len(p),'pairs, worst SMD',round(qc.matched.abs().max(),3),flush=True)
    save(pd.concat(tables,ignore_index=True),'pairs')
    save(pd.concat(balance,ignore_index=True),'balance')
    save(pd.DataFrame(details),'designs')


if __name__ == '__main__':
    atlas = pd.read_table(OUT8/'motifs.tsv.gz')
    architecture(atlas)
    design(atlas[atlas.eligible].reset_index(drop=True))
