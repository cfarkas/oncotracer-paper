"""Aggregate independent public Hi-C maps at the matched motif positions.

Use the same interval pairs for every donor and both positions. Each donor
contributes one mean contact map and one near-minus-distant insulation score.
"""
from itertools import combinations
from scipy.stats import false_discovery_control

import numpy as np
import pandas as pd
from pyliftover import LiftOver

from inputs import FIG, OUT, OUT8, RAW8, TMP, pool
from domain_maps import BIN, RESULT, MTAB, B2, SETS, insulation
from profiles import selected, coordinates
from study_paths import STRIDE

HALF = 10
I,J = np.triu_indices(2*HALF,2)
CROSS = (I<HALF) & (J>=HALF)
CHROMS = np.arange(1,23)
MAPS = pd.read_table(OUT8/'remap_cohorts.tsv')


def lift_sites():
    """Require an unambiguous, reciprocal conversion of the motif midpoint."""
    fwd = LiftOver(str(FIG.parent/'Fig4/inputs/references/hg38ToHg19.over.chain.gz'))
    rev = LiftOver(str(RAW8/'blood/hg19ToHg38.over.chain.gz'))
    sites = {}
    def cut(x):
        c,bp = divmod(int(x), STRIDE)
        chrom = 'chr'+str(c)
        match = fwd.convert_coordinate(chrom,bp)
        if not match or len(match)!=1 or match[0][0]!=chrom:
            return -1
        _, pos, strand, _ = match[0]
        back = rev.convert_coordinate(chrom,pos)
        if not back or len(back)!=1 or back[0][:3]!=(chrom,bp,strand):
            return -1
        return c*STRIDE + (pos + BIN//2)//BIN
    # Keep all six previously inspected contact sets in the correction.
    previous = ['MA1099.2','MA1122.1','MA0811.1','MA0751.1','MA0139.1','MA1564.1']
    screen = pd.read_table(OUT/'contrasts.tsv')
    past = screen.query("matrix in @previous and design=='Insulation Strong' and "
                        "track=='All motifs' and mark=='5mC'")
    union = pd.concat([selected(),past]).drop_duplicates(['matrix','track','design'])
    assert union.symbol.is_unique and len(past)==6
    for row in union.itertuples():
        z = coordinates(row)
        a = np.array([cut(x) for x in z.ravel()]).reshape(z.shape)
        a = a[(a>=0).all(1)]
        assert (a[:,0]//STRIDE==a[:,1]//STRIDE).all()
        sites[row.symbol] = a
    return sites


def reference(profile):
    """Use exactly the coverage filter and distance adjustment of the TAD caller."""
    scores, matrices = [], []
    with np.load(RESULT/(profile+'.npz')) as f:
        for c in CHROMS:
            a = f[str(c)]
            scores.append(insulation(a))
            coverage = a[:,2:20].sum(1).astype(float)
            for gap in range(2,20):
                coverage[gap:] += a[:-gap,gap]
            good = coverage>=max(1,.2*np.median(coverage[coverage>0]))
            norm = np.zeros((len(a),20),dtype='f4')
            for gap in range(2,20):
                v = a[:-gap,gap]
                expected = v[good[:-gap] & good[gap:]].mean()
                norm[:-gap,gap] = (v+.5)/(expected+.5)
            matrices.append(norm)
    np.save(TMP/(profile+'_norm.npy'),np.vstack(matrices))
    return np.concatenate(scores), np.cumsum([0,0]+list(map(len,scores)))


def measure(profile):
    a = np.load(TMP/(profile+'_norm.npy'),mmap_mode='r')
    output = []
    for z in common.values():
        pix = a[z[:,:,None]-HALF+I, J-I]
        # Compare a second implementation with the per-bin insulation routine.
        insulation_here = np.log2(pix[:,:,CROSS].mean(2)/pix[:,:,~CROSS].mean(2))
        np.testing.assert_allclose(insulation_here,score_lookup[profile][z],atol=2e-6)
        output.append(pix.mean(0,dtype='f8'))
    return np.stack(output)


def permute(values, first):
    # Exhaustive donor-level reassignments within a single study.
    idx = np.arange(len(values))
    def difference(mask):
        return values[mask].mean(0)-values[~mask].mean(0)
    effect = difference(first)
    null = np.stack([difference(np.isin(idx,take)) for take in combinations(idx,int(first.sum()))])
    return effect, (abs(null)>=abs(effect)-1e-10).mean(0), len(null)


def run():
    global common,score_lookup
    sites = lift_sites()
    with pool(16) as workers:
        result = list(workers.map(reference, MAPS.profile))
    score_lookup = {p:score for p,(score,_) in zip(MAPS.profile,result)}
    starts = result[0][1]
    assert all(np.array_equal(x,starts) for _,x in result)
    valid = np.isfinite(np.stack(list(score_lookup.values()))).all(axis=0)
    common, matched = {}, []
    for symbol,a in sites.items():
        chrom, cut = np.divmod(a,STRIDE)
        z = starts[chrom]+cut
        z = z[(cut<np.diff(starts)[chrom]).all(1)]
        z = z[valid[z].all(1)]
        print(symbol, len(z), 'complete pairs across all maps', flush=True)
        assert len(z)>0 and (z[:,0]!=z[:,1]).all()
        common[symbol] = z
        matched.append(dict(symbol=symbol,reciprocal_pairs=len(a),complete_pairs=len(z),
                            near_bins=len(np.unique(z[:,0])),distant_bins=len(np.unique(z[:,1]))))
    qc = pd.DataFrame(matched)
    qc['eligible_for_display'] = qc.complete_pairs > 100
    print(qc.to_string(index=False),flush=True)
    with pool(14) as workers:
        raw = np.stack(list(workers.map(measure,MAPS.profile)))
    # score[map,motif,position]. Repeated motif positions within a 50 kb bin
    # retain their match weights. Inference is always at donor level.
    scores = np.stack([np.stack([v[z].mean(0) for z in common.values()]) for v in score_lookup.values()])
    donors = MAPS[['series','group','donor']].drop_duplicates().reset_index(drop=True)
    def collapse(x):
        return np.stack([x[MAPS.donor.eq(d)].mean(axis=0) for d in donors.donor])
    raw,scores = collapse(raw),collapse(scores)
    track, metrics, comparisons = [],[],[]
    for series,group in SETS:
        use = (donors.series==series)&(donors.group==group)
        median = np.median(np.log2(raw[use]),axis=0)
        for i,symbol in enumerate(common):
            for side,label in enumerate(('Near','Distant')):
                track.append(pd.DataFrame(dict(series=series,group=group,n=use.sum(),symbol=symbol,
                             position=label,pairs=len(common[symbol]),left_kb=(I-HALF)*50,
                             right_kb=(J-HALF)*50, log2_OE=median[i,side])))
            for k in donors.index[use]:
                left,right = scores[k,i]
                metrics.append(dict(series=series,group=group,donor=donors.donor[k],symbol=symbol,
                               near=left,distant=right,near_minus_distant=left-right,
                               # Crossing divided by same-side contacts at each position.
                               # The percent display is monotone in the log contrast.
                               reduction_pct=100*(1-np.exp2(left-right))))
    gap = scores[:,:,0]-scores[:,:,1]
    for series,first,second in [(MTAB,'T-ALL','AML'),(B2,'B-ALL','Healthy BM')]:
        use = donors.series.eq(series)
        effect,p,n = permute(gap[use],donors.loc[use,'group'].eq(first).to_numpy())
        comparisons.append(pd.DataFrame(dict(series=series,first=first,second=second,symbol=list(common),
                                             assignments=n,delta_log2=effect,p=p)))
    tests = pd.concat(comparisons,ignore_index=True)
    tests['q'] = false_discovery_control(tests.p.to_numpy())
    print(tests.groupby('series')[['p','q']].min(),flush=True)
    for name,frame in [('contact_qc',qc),('maps',pd.concat(track)),('insulation',pd.DataFrame(metrics)),
                       ('contact_tests',tests)]:
        frame.to_csv(OUT/(name+'.tsv'),sep='\t',index=False,float_format='%.10g')


if __name__=='__main__':
    run()
