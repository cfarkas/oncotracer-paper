"""Screen motif windows across blood and marrow profiles with study and specimen strata."""
from itertools import combinations
from math import comb,prod
import time
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control
from inputs import TMP,OUT,TF,META,PROOF,pool
from match_sites import CASES,DESIGNS,TRACKS
from measure import signed_rank,holm
from domain_positions import exact_tail

REFERENCE='MA0139.1'
LOCAL=META.study.eq('This Study').to_numpy()
PUBLIC=~LOCAL
LABELS=META.subtype.eq('ALL').to_numpy()
MARKS=['5mC','5hmC']

def weights(frame):
    strata=frame.study+' | '+frame.tissue
    labels=frame.subtype.eq('ALL').astype(float)
    residual=(labels-labels.groupby(strata).transform('mean')).to_numpy()
    return residual/(residual@residual)

def init_exact(mask=CASES):
    # Reuse all combinations within each stratum. Complement to save work
    # when ALL is the larger group. Each profile stays intact.
    global parts,weights_full,total,permutation_mask
    permutation_mask=mask
    frame=META[mask].reset_index(drop=True)
    weights_full=weights(frame)
    tags=frame.study+' | '+frame.tissue
    parts=[]
    for _,ix in tags.groupby(tags).indices.items():
        k=int(frame.subtype.eq('ALL').to_numpy()[ix].sum())
        if k==0 or k==len(ix): continue
        sign=1 if k<=len(ix)-k else -1
        k=min(k,len(ix)-k)
        n=comb(len(ix),k)
        index=np.fromiter(combinations(range(len(ix)),k),dtype=np.dtype(('i4',(k,))),count=n)
        parts.append((ix,index,sign))
    parts.sort(key=lambda elt:-len(elt[1]))
    total=prod(len(i) for _,i,_ in parts)
    return total

def exact(x):
    # Equivalent to domain_positions.exact_tail. Enumeration in each
    # block lets a binary search count both tails of the joint distribution.
    y=x[permutation_mask]
    effect=y@weights_full
    cutoff=abs(effect)/(weights_full@weights_full)-1e-9
    if cutoff<=0: return 1.
    offset=np.zeros(1)
    for j,(ix,ind,sign) in enumerate(parts):
        centered=sign*(y[ix]-y[ix].mean())
        sums=centered[ind].sum(1)
        if j==0: first=np.sort(sums)
        else: offset=np.add.outer(offset,sums).ravel()
    low=first.searchsorted(-cutoff-offset,side='right')
    high=len(first)-first.searchsorted(cutoff-offset,side='left')
    return (low.sum()+high.sum())/total

def arrays(r,prefix='m_'):
    key=r.track[0]+str(DESIGNS.index(r.design))
    with np.load(TMP/(prefix+r.matrix+'.npz')) as f:
        n=f[key+'totals'].astype(float)
        equal=f[key+'equal']*100
        equal[f[key+'nsite']<20]=np.nan
        return 100*n[:,:,1:]/np.where(n[:,:,[0]]>=50,n[:,:,[0]],np.nan),equal

def fitted(y,mask=CASES):
    if not np.isfinite(y[mask]).all(): return np.nan
    return y[mask]@weights(META[mask])

def one(r):
    base=dict(matrix=r.matrix,symbol=r.symbol,design=r.design,track=r.track,pairs=r.pairs,
              max_smd=r.max_smd,min_calls=r.min_calls)
    values,equal=arrays(r)
    ref=refs[r.track,r.design]
    result=[]
    for k,mark in enumerate(MARKS):
        left,right=values[:,:,k].T
        gap=left-right
        raw=gap[CASES]
        gap_equal=equal[:,0,k]-equal[:,1,k]
        standard=ref[:,0,k]-ref[:,1,k]
        assert np.isfinite(raw).all()
        dep=gap[LOCAL]
        main=fitted(gap)
        # |A| = |B| iff A=B or A=-B. The intersection-union test must reject both.
        minus=exact(gap-standard) if r.matrix!=REFERENCE else 1.
        plus=exact(gap+standard) if r.matrix!=REFERENCE else 1.
        row=dict(**base,mark=mark,delta_pp=main,p=exact(gap),
                 near_delta=fitted(left),distant_delta=fitted(right),
                 p_near=exact(left),p_distant=exact(right),
                 all_near=left[LABELS].mean(),all_distant=right[LABELS].mean(),
                 aml_near=left[CASES&~LABELS].mean(),aml_distant=right[CASES&~LABELS].mean(),
                 local_pp=fitted(gap,CASES&LOCAL),public_pp=fitted(gap,PUBLIC),equal_pp=fitted(gap_equal),
                 benchmark_pp=fitted(standard),difference_vs_ctcf=main-fitted(standard),
                 p_difference=minus,p_magnitude=max(minus,plus),
                 local16_mean=dep.mean(),p_local16=signed_rank(dep) if np.isfinite(dep).all() else np.nan,
                 public37_mean=gap[PUBLIC].mean(),all46_mean=raw.mean(),negative46=(raw<0).sum())
        result.append(row)
    return result

def adjust(frame,key,tag,mask=None):
    ok=frame[key].notna()
    if mask is not None: ok&=mask
    levels=frame.loc[ok,key].to_numpy()
    frame.loc[ok,'holm'+tag]=holm(levels)
    frame.loc[ok,'q'+tag]=false_discovery_control(levels)

def run():
    global refs
    start=time.monotonic()
    nperm=init_exact()
    assert nperm==2735132400
    qc=pd.read_table(OUT/'eligibility.tsv')
    sel=qc[qc.eligible].copy()
    refs={(r.track,r.design):arrays(r)[0] for r in sel[sel.matrix.eq(REFERENCE)].itertuples()}
    assert len(refs)==4
    jobs=list(sel.to_dict(orient='records'))
    records=[]
    from types import SimpleNamespace
    with pool(32) as workers:
        for j,p in enumerate(workers.map(one,[SimpleNamespace(**row) for row in jobs],chunksize=2),1):
            records.extend(p)
            if j%100==0: print(j,'of',len(jobs),'elapsed',round(time.monotonic()-start,1),flush=True)
    d=pd.DataFrame(records)
    adjust(d,'p','')
    # Components, magnitude comparisons and local paired tests are separate families.
    for key in ['p_near','p_distant']:
        other='p_near' if key=='p_distant' else 'p_distant'
        levels=np.r_[d[key],d[other]]
        d['q_'+key[2:]]=false_discovery_control(levels)[:len(d)]
        d['holm_'+key[2:]]=holm(levels)[:len(d)]
    adjust(d,'p_magnitude','_magnitude',~d.symbol.eq('CTCF'))
    adjust(d,'p_local16','_local16')
    d['stronger_abs']=d.delta_pp.abs()>d.benchmark_pp.abs()+1e-9
    d['both_studies']=(d.local_pp*d.public_pp>0)&(d.local_pp*d.delta_pp>0)
    d['equal_direction']=d.equal_pp*d.delta_pp>0
    d=d.sort_values(['p','matrix','design','mark','track'])
    assert np.allclose(d.near_delta-d.distant_delta,d.delta_pp)
    assert np.allclose(d.query("matrix==@REFERENCE and track=='ENCODE' and design=='Insulation Strong' and mark=='5mC'").delta_pp,-3.888836699)
    d.to_csv(OUT/'contrasts.tsv',sep='\t',index=False,float_format='%.12g')
    print('Pooled: tests, BH, Holm, magnitude BH, magnitude Holm',len(d),
          (d.q<.05).sum(),(d.holm<.05).sum(),(d.q_magnitude<.05).sum(),(d.holm_magnitude<.05).sum())
    print('Elapsed seconds',round(time.monotonic()-start,1))

if __name__=='__main__':
    run()
