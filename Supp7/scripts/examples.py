"""Draw source profiles for significant public contrasts, without retesting bins.

The interval for each example is a complete leukemia TAD, except RUNX1, whose
original endpoint compares a 40-kb boundary window with local interior CpGs.
"""
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control

from blood_counts import MAPS, CACHE, PUBLIC, N, BIN, OUT8, coords, save
from public_inputs import TARGETS

# Use the smallest subtype q-value that overlaps the named RefSeq start for
# each mark within each selected gene neighborhood. Genes are illustrative.
EXAMPLES = {'RUNX1':'Modified', 'PAX5':'5hmC','EBF1':'5mC','ETS1':'5mC','KIT':'5hmC'}


def read(name):
    return pd.read_table(OUT8/(name+'.tsv'))


def choose():
    a = read('blood_subtypes')
    genes = read('blood_genes')
    # Preserve the original Holm test. Also compute BH q values over the
    # entire regional family, including intervals outside the figure.
    ext = read('extension_tests').query("endpoint=='Locus'").copy()
    valid = ext.p.notna()
    assert ext.loc[valid,'family_n'].eq(valid.sum()).all() and valid.sum()==21
    ext.loc[valid,'q'] = false_discovery_control(ext.loc[valid,'p'].to_numpy())
    save(ext,'regional_fdr')
    out = []
    for gene,mark in EXAMPLES.items():
        chrom,lo = MAPS[gene]
        if gene=='RUNX1':
            z = ext[(ext.locus==gene)&(ext.endpoint=='Locus')&(ext.mark==mark)&(ext.source==PUBLIC)]
            row = z.iloc[0]
            assert len(z)==1 and row.holm_p<.05
            out.append(dict(locus=gene,chr=chrom,start=TARGETS[gene]-20_000,end=TARGETS[gene]+20_000,
                            mark=mark,contrast='Boundary minus interior',estimate=row.difference,
                            correction='Holm',adjusted_p=row.holm_p,display_q=row.q,primary_curve=True,n=row.n))
            continue
        pos = genes[(genes.locus==gene)&(genes.gene==gene)].pos.item()
        hits = a[(a.chr==chrom)&(a.start<=pos)&(a.end>pos)&(a.external_q<.05)]
        assert mark in hits.mark.values
        for k,g in hits.groupby('mark'):
            r = g.sort_values(['external_q','start','end']).iloc[0]
            assert lo <= r.start < r.end <= lo+N*BIN
            out.append(dict(locus=gene,chr=chrom,start=r.start,end=r.end,mark=k,
                            contrast='ALL minus AML, centered, adjusted for tissue',
                            estimate=r.external_delta,correction='BH',adjusted_p=r.external_q,display_q=r.external_q,
                            primary_curve=(k==mark),n=37))
    return pd.DataFrame(out)


def collect():
    # Keep one contribution per accession, rather than pooling deeper and
    # shallower libraries. The x positions have no separate significance test.
    grid = np.load(CACHE/'coordinate_grid.npy',mmap_mode='r')
    z = coords(grid[:,0],grid[:,1])
    # Two consecutive 20-kb bins exactly span the tested RUNX1 endpoint.
    # Use identical track resolution for all five views, independently of Hi-C.
    step = 20_000
    nbin = N*BIN//step
    bounds = {g:z.searchsorted(coords(MAPS[g][0],MAPS[g][1]+step*np.arange(nbin+1)))
              for g in EXAMPLES}
    units = read('combined_units')
    cohort = units[(units.study==PUBLIC)&(units.endpoint=='Locus')&(units.mark=='Modified')]
    assert len(cohort)==cohort.unit.nunique()==38
    totals = []
    for sample in cohort.itertuples():
        counts = np.memmap(CACHE/(sample.unit+'.counts'),mode='r',dtype='<u2').reshape(-1,3)
        for gene,mark in EXAMPLES.items():
            if gene!='RUNX1' and sample.group=='MPAL':
                continue
            b = bounds[gene]
            c,lo = MAPS[gene]
            n,m,h = np.diff(np.vstack([np.zeros(3,dtype='i8'),
                                      counts[b[0]:b[-1]].cumsum(0,dtype='i8')])[b-b[0]],axis=0).T
            assert np.all(n>=m+h)
            starts = lo+step*np.arange(nbin)
            group = 'Leukemia' if gene=='RUNX1' else ('AML' if sample.group=='AML' else 'ALL')
            totals.append(pd.DataFrame(dict(locus=gene,chr=c,start=starts,end=starts+step,
                         unit=sample.unit,subtype=sample.group,arm=group,total=n,m=m,h=h)))
    d = pd.concat(totals,ignore_index=True)
    for mark,val in [('5mC',d.m),('5hmC',d.h),('Modified',d.m+d.h)]:
        d[mark] = 100*val/d.total.where(d.total>=10)
    save(d,'example_profiles')
    mean = d.groupby(['locus','chr','start','end','arm'],as_index=False).agg(
        n=('5mC','count'),m=('5mC','mean'),h=('5hmC','mean'),modified=('Modified','mean'))
    mean.loc[mean.n<4,['m','h','modified']] = np.nan
    save(mean,'example_means')
    save(choose(),'example_tests')




def replication():
    """Check robustness to representation of each site and to individual samples.

    Repeat the two existing site-weighting checks unchanged in the public
    series. Keep the original study P values in their original families.
    """
    from scipy.stats import binomtest
    from blood_counts import WORK
    from features import save
    pub = read('combined_units')
    pub = pub[(pub.endpoint=='Genome')&(pub.mark=='5mC')&(pub.study==PUBLIC)]
    pairs = read('pairs').query("design=='GM12878 20 kb'")[['edge','interior']].to_numpy()
    obs = []
    for r in pub.itertuples():
        a = np.load(WORK/'external'/(r.unit+'.npz'))['counts'][pairs].astype(float)
        total = a[:,:,0]
        m = a[:,:,1]
        ok = total>0
        both = ok.all(1)
        assert both.sum()>=20 and ok.sum(0).min()>=50
        x = np.divide(100*m,total,out=np.full_like(m,np.nan),where=ok)
        for method,val in [('Pooled',100*m.sum(0)/total.sum(0)),
                           ('Equal sites',np.nanmean(x,axis=0)),
                           ('Both observed',x[both].mean(0))]:
            if method=='Pooled':
                np.testing.assert_allclose(val,[r.boundary,r.interior])
            obs.append(dict(study=PUBLIC,unit=r.unit,group=r.group,tissue=r.tissue,
                            method=method,boundary=val[0],interior=val[1],difference=val[0]-val[1],
                            covered_pairs=both.sum()))
    local = read('by_person').query("design=='GM12878 20 kb' and mark=='5mC'").copy()
    local = local[local.method.isin(['Pooled','Equal sites','Both observed'])].rename(columns={'donor':'unit'})
    local['study']='This Study'
    pp = pd.concat([local[['unit','group','study','method','boundary','interior','difference']],
                    pd.DataFrame(obs)],ignore_index=True)
    save(pp,'boundary_replication')
    other = read('sensitivity_tests')
    external = read('extension_tests')
    results = []
    rng = np.random.default_rng(488576)
    for (s,method),g in pp.groupby(['study','method']):
        v = g.difference.dropna().to_numpy()
        if s=='This Study':
            row = other[(other.method==method)&(other.design=='GM12878 20 kb')&(other.mark=='5mC')].iloc[0]
        elif method=='Pooled':
            row = external[(external.source==PUBLIC)&(external.endpoint=='Genome')&(external.mark=='5mC')].iloc[0]
        else:
            row = None
        lo,hi = (row.low,row.high) if row is not None else np.quantile(
            rng.choice(v,(20000,len(v)),replace=True).mean(1),[.025,.975])
        if row is not None:
            assert row.n==len(v) and np.isclose(row.difference,v.mean())
        omit = (v.sum()-v)/(len(v)-1)
        results.append(dict(study=s,method=method,n=len(v),lower=int((v<0).sum()),
                            boundary=g.boundary.mean(),interior=g.interior.mean(),
                            difference=v.mean(),low=lo,high=hi,omit_min=min(omit),omit_max=max(omit),
                            p=row.p if row is not None else binomtest(int((v<0).sum()),int((v!=0).sum())).pvalue,
                            holm_p=row.holm_p if row is not None else np.nan))
    out = pd.DataFrame(results)
    ix = out[out.holm_p.isna()].sort_values('p').index
    assert len(ix)==2
    out.loc[ix,'holm_p']=np.minimum(1,np.maximum.accumulate(out.loc[ix,'p'].to_numpy()*[2,1]))
    save(out,'boundary_checks')


if __name__=='__main__':
    collect()
    replication()
