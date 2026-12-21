"""Participant-level methylation contrasts, coverage checks and local Hi-C views."""
import itertools
import json
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from features import EDGES, LOCI, WORK, RAW8, OUT8, RAW, SAMPLES, domain_map, save
from boundaries import PRIMARY

MAIN = ['GM12878 20 kb','Cortex 20 kb']
MARKS = ['5mC', '5hmC']
MIN_CALLS = 50
ID = ['cohort','donor','group']
GRID = ['design','method','mark']
CORE = (EDGES[:-1] >= -100) & (EDGES[1:] <=100)


def percentages(counts, limit):
    total = counts.sum(axis=-1)
    return np.divide(counts[...,1:]*100.,total[...,None],
                     out=np.full(counts[...,1:].shape,np.nan),where=total[...,None]>=limit)


def extract():
    pairs = pd.read_table(OUT8/'pairs.tsv')
    measures, bins, chrom = [], [], []
    for row in SAMPLES.to_dict('records'):
        counts = np.load(WORK/(row['sample']+'.npz'))['counts'].astype('i8')
        for name, design in pairs.groupby('design',sort=False):
            if (row['group']=='CNS') != name.startswith(('Cortex','Hippocampus')):
                continue
            z = counts[design[['edge','interior']].to_numpy()]
            local = z[:,:,CORE,:].sum(axis=2)
            complete = (local.sum(2)>0).all(1)
            base = dict(**row,design=name,n_pairs=len(design),covered_pairs=int(complete.sum()))
            options = [('Pooled',local,MIN_CALLS)]
            if name in MAIN:
                options += [('500 calls',local,500), ('Equal sites',local,MIN_CALLS),
                            ('Both observed',local[complete],20),('Motif only',z[:,:,6,:],MIN_CALLS)]
                for side, typ in enumerate(['Boundary','Interior']):
                    b = z[:,side].sum(axis=0)
                    pk = percentages(b,20)
                    for k,(x,y) in enumerate(zip(EDGES[:-1],EDGES[1:])):
                        bins.append(dict(**base, region=typ, start=x, end=y, calls=b[k].sum(),
                                         m=b[k,1],h=b[k,2],m_pct=pk[k,0],h_pct=pk[k,1]))
                for c in range(1,23):
                    b = local[design.chr.to_numpy()==c].sum(axis=0)
                    chrom.append(dict(**base,chrom=c,edge=b[0].sum(),inside=b[1].sum(),
                                      m_edge=b[0,1],m_inside=b[1,1],h_edge=b[0,2],h_inside=b[1,2]))
            for method, regions, limit in options:
                obs = (regions.sum(2)>0).sum(0)
                total = regions.sum(0)
                frac = percentages(total,limit)
                if method in ['Equal sites','Both observed']:
                    value = percentages(regions,1)
                    frac = np.nansum(value,axis=0)/np.maximum(1,obs[:,None])
                    frac[obs<limit]=np.nan
                if not np.isfinite(frac).all():
                    frac[:] = np.nan
                for k,mark in enumerate(MARKS):
                    measures.append(dict(**base,method=method,mark=mark,minimum=limit,
                                         boundary_sites=obs[0],interior_sites=obs[1],
                                         boundary_calls=total[0].sum(),interior_calls=total[1].sum(),
                                         marked_boundary=total[0,k+1],marked_interior=total[1,k+1],
                                         boundary=frac[0,k],interior=frac[1,k],
                                         difference=frac[0,k]-frac[1,k]))
    x = pd.DataFrame(measures)
    save(x,'by_library')
    ch = pd.DataFrame(chrom)
    save(ch,'by_chromosome')
    b = pd.DataFrame(bins)
    save(b,'by_bin')
    # Require both sets to contribute to each participant's point at a given distance.
    b = b[b.groupby(['sample','start']).m_pct.transform('count')==2]
    t = b.groupby(ID+['start','end','region'],as_index=False)[['m_pct','h_pct']].mean()
    profiles = t.groupby(['cohort','region','start','end'],as_index=False).agg(
        n=('donor','size'),m=('m_pct','mean'),h=('h_pct','mean'),
        m_se=('m_pct','sem'),h_se=('h_pct','sem'))
    save(profiles,'profiles')
    d = x.groupby(ID+GRID,as_index=False)[['boundary','interior','difference']].mean()
    save(d,'by_person')
    jackknife(ch)
    return d


def jackknife(ch):
    """Check if a single chromosome accounts for a participant-level contrast."""
    result = []
    measurements = ['edge','inside','m_edge','m_inside','h_edge','h_inside']
    for c in range(1,23):
        x = ch[ch.chrom!=c].groupby(['sample']+ID,as_index=False)[measurements].sum()
        x = x[(x.edge>=MIN_CALLS)&(x.inside>=MIN_CALLS)]
        for mark,code in zip(MARKS,['m','h']):
            x['d'] = 100*(x[code+'_edge']/x.edge-x[code+'_inside']/x.inside)
            for cohort,y in x.groupby('cohort'):
                val = y.groupby('donor').d.mean()
                result.append(dict(omitted_chr=c,cohort=cohort,mark=mark,n=len(val),difference=val.mean()))
    save(pd.DataFrame(result),'leave_chr_out')


def signed_rank(x):
    """Enumerate all signs of nonzero signed ranks, retaining ties with midranks."""
    a = x[x!=0]
    ranks = rankdata(abs(a))
    observed = abs(np.sign(a)@ranks)
    sums = np.zeros(1)
    for r in ranks:
        sums = np.r_[sums+r,sums-r]
    return (abs(sums)>=observed-1e-9).mean()


def holm(p):
    order = np.argsort(p)
    answer = np.empty(len(order))
    answer[order] = np.minimum(1,np.maximum.accumulate(p[order]*np.arange(len(order),0,-1)))
    return answer


def comparisons(d):
    rng = np.random.default_rng(200812)
    results = []
    for key,a in d.dropna().groupby(GRID+['cohort'],sort=True):
        x = a.difference.to_numpy()
        low,high = np.percentile(rng.choice(x,(20000,len(x))).mean(1), [2.5,97.5])
        primary = key[0] in MAIN and key[1]=='Pooled'
        results.append(dict(zip(GRID+['cohort'],key),n=len(x),negative=int((x<0).sum()),
                            boundary=a.boundary.mean(),interior=a.interior.mean(),
                            difference=x.mean(),low=low,high=high,median=np.median(x),
                            primary=primary,p=signed_rank(x) if primary else np.nan))
    t = pd.DataFrame(results)
    assert t.primary.sum()==4
    t.loc[t.primary,'holm_p'] = holm(t.loc[t.primary,'p'].to_numpy())
    save(t,'comparisons')
    print(t[t.primary].round(5).to_string(index=False))
    # Only peripheral-blood cases are comparable to the peripheral-blood controls.
    eligible = SAMPLES[(SAMPLES.material=='Peripheral blood') & (SAMPLES.cohort=='Blood / marrow')]
    sub = d[d.design.eq(MAIN[0]) & d.method.eq('Pooled') & d.donor.isin(eligible.donor)].dropna()
    save(sub,'peripheral_blood')
    tests = []
    for mark,a in sub.groupby('mark'):
        values = a.difference.to_numpy()
        case = a.group.to_numpy()!='Control'
        n = int(case.sum())
        observed = values[case].mean()-values[~case].mean()
        all_labels = np.array(list(itertools.combinations(range(len(values)),n)))
        sums = values[all_labels].sum(1)
        stats = sums/n-(values.sum()-sums)/(len(values)-n)
        tests.append(dict(mark=mark,patients=n,controls=len(values)-n,
                          patient_mean=values[case].mean(),control_mean=values[~case].mean(),
                          difference=observed,labelings=len(stats),p=(abs(stats)>=abs(observed)-1e-9).mean()))
    t = pd.DataFrame(tests)
    t['holm_p'] = holm(t.p.to_numpy())
    save(t,'case_control')
    print(t.round(4).to_string(index=False))


def regional():
    """Normalize public contacts by mean contact count at each distance within the window."""
    regions = np.load(WORK/'loci.npy')
    tss = pd.read_table(RAW/'refseq_tss.tsv')
    genes = {'RUNX1':['ATP5PO','KCNE2','RCAN1','RUNX1','CBR1','MORC3'],
             'PDGFRA':['FIP1L1','LNX1','PDGFRA','KIT','KDR','CLOCK']}
    desc, tracks, names, domains = [], [], [], []
    for r,(locus,(ref,f,c,lo,hi)) in enumerate(LOCI.items()):
        j = json.loads((RAW8/f).read_text())
        raw = np.array(j['data'],dtype=float)
        assert raw.shape==(112,112) and np.array_equal(raw,raw.T)
        assert j['x_chrom']==j['y_chrom']==f'chr{c}'
        assert j['resolution']==25000 and j['x_start']==j['y_start']==lo and j['x_end']==j['y_end']==hi
        # Use the same 50-kb bins for both public matrices. Ignore the self bin.
        matrix = raw.reshape(56,2,56,2).sum(axis=(1,3))
        for k in range(1,56):
            diag = matrix.diagonal(k)
            for i,v in enumerate(diag):
                desc.append(dict(locus=locus,reference=ref,chrom=c,bin1=lo+50000*i,
                                 bin2=lo+50000*(i+k),observed=int(v),expected=diag.mean(),
                                 log2_OE=np.log2((v+.5)/(diag.mean()+.5))))
        t,_,_ = domain_map(ref)
        domains.append(t[(t.chr==c)&(t.end>lo)&(t.start<hi)].assign(locus=locus,reference=ref))
        genes_near = tss[(tss.chrom==c)&tss.pos.between(lo,hi)&tss.gene.isin(genes[locus])]
        names.append(genes_near.assign(locus=locus))
        for u,row in enumerate(SAMPLES.to_dict('records')):
            if (row['group']=='CNS') != (locus=='PDGFRA'):
                continue
            b = regions[u,r]
            pct = percentages(b,10)
            for i in range(56):
                tracks.append(dict(**row,locus=locus,chrom=c,mid=lo+50_000*i+25000,total=b[i].sum(),
                                   m=b[i,1],h=b[i,2],m_pct=pct[i,0],h_pct=pct[i,1]))
    save(pd.DataFrame(desc),'HiC')
    save(pd.concat(domains),'domains')
    save(pd.concat(names),'genes')
    a = pd.DataFrame(tracks)
    save(a,'locus_libraries')
    bycode = a.groupby(ID+['locus','mid'],as_index=False)[['m_pct','h_pct']].mean()
    bycode['series'] = bycode.group.map({'ALL':'Leukemia','AML':'Leukemia','Control':'Controls','CNS':'CNS tumors'})
    g = bycode.groupby(['locus','series','mid'],as_index=False).agg(n=('m_pct','count'),
                            m=('m_pct','mean'),h=('h_pct','mean'),m_sd=('m_pct','std'),h_sd=('h_pct','std'))
    g.loc[g.n<3,['m','h','m_sd','h_sd']]=np.nan
    save(g,'locus_means')


if __name__=='__main__':
    comparisons(extract())
    regional()
