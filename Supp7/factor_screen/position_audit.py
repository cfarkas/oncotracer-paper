"""Reconstruct adjusted percentages, verify permutation P and control multiplicity.

For a stratum with n1 ALL and n0 AML the weight is proportional to n1*n0/(n1+n0).
The standardized means therefore have the same population mix and their
difference recovers the adjusted coefficient used in the original screen.
"""
from types import SimpleNamespace
from itertools import combinations
from math import comb, prod
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control
from inputs import OUT, META, OUT8, pool
from contrasts import CASES, MARKS, LABELS, LOCAL, arrays, fitted
from domain_positions import exact_tail

KEY=['matrix','symbol','track','design','mark']
EFFECT_PP=5  # Descriptive guide only. Every test still enters the adjustment.


def blocks(frame):
    strata = frame.groupby(['study','tissue']).indices
    is_all = frame.subtype.eq('ALL').to_numpy()
    result=[]
    for ids in strata.values():
        a,b = ids[is_all[ids]], ids[~is_all[ids]]
        if len(a) and len(b):
            result.append((a,b,len(a)*len(b)/len(ids)))
    return result


def adjust(y, table):
    a = np.array([y[i].mean(0) for i,_,_ in table])
    b = np.array([y[i].mean(0) for _,i,_ in table])
    w = [v for _,_,v in table]
    return np.average(a,axis=0,weights=w),np.average(b,axis=0,weights=w)


def audit(block):
    # This separate implementation recomputes the tails from within-stratum
    # differences without using the screening routine's regression coefficients.
    frame = META[CASES].reset_index(drop=True)
    strata = blocks(frame)
    rows = [SimpleNamespace(**r) for r in block]
    pcts = [arrays(r)[0][CASES,:,MARKS.index(r.mark)] for r in rows]
    y = np.stack([x for a in pcts for x in (a[:,0],a[:,1],a[:,0]-a[:,1])],axis=1)
    aa,bb = adjust(y,strata)
    observed = (aa-bb)*sum(w for a,b,w in strata)
    p,total = exact_tail(frame,y,observed)
    assert total==prod(comb(len(a)+len(b),len(a)) for a,b,_ in strata)==2735132400
    records=[]
    for j,r in enumerate(rows):
        k=3*j
        np.testing.assert_allclose((aa-bb)[k:k+3],[r.near_delta,r.distant_delta,r.delta_pp],atol=1e-9)
        np.testing.assert_allclose(p[k:k+3],[r.p_near,r.p_distant,r.p],atol=1e-12,rtol=1e-10)
        for m,label in enumerate(['near','distant']):
            x=aa[k+m]
            b=bb[k+m]
            row={key:getattr(r,key) for key in KEY}
            log2fc=np.log2(x/b) if x>0 and b>0 else np.nan
            v=pcts[j][:,m]
            records.append(dict(**row,position=label,pairs=r.pairs,ALL_adjusted=x,AML_adjusted=b,
                                delta_pp=x-b,log2_fold=log2fc,p=p[k+m],q=getattr(r,'q_'+label),
                                q_interaction=r.q,interaction_pp=r.delta_pp,
                                local_pp=local_weights@v,public_pp=public_weights@v))
    return records


def by_study(name):
    frame=META[CASES].reset_index(drop=True)
    use=frame.study.eq(name).to_numpy()
    out=np.zeros(len(frame))
    x,y=adjust(np.eye(use.sum()),blocks(frame[use].reset_index(drop=True)))
    out[use]=x-y
    return out


def run():
    global local_weights,public_weights
    local_weights=by_study('This Study')
    public_weights=by_study('GSE280090')
    results=pd.read_table(OUT/'contrasts.tsv')
    rows=results.to_dict('records')
    batches=[]
    with pool(24) as workers:
        for j,b in enumerate(workers.map(audit,[rows[i:i+16] for i in range(0,len(rows),16)]),1):
            batches.append(b)
            if j%10==0:
                print('Checked',min(j*16,len(rows)),'of',len(rows),'matrix and mark combinations',flush=True)
    pos=pd.DataFrame([r for batch in batches for r in batch])
    np.testing.assert_allclose(false_discovery_control(pos.p),pos.q,atol=1e-10)
    pos['q_BY']=false_discovery_control(pos.p,method='by')
    # Additional robustness check for the choice of separate interaction and
    # component families. No hypothesis is removed based on the plotted effect size.
    joined=false_discovery_control(np.r_[pos.p,results.p])
    pos['q_joint']=joined[:len(pos)]
    pos['q_interaction_joint']=np.repeat(joined[len(pos):],2)
    pos['passes_fdr']=pos.q<.05
    pos['at_least_5pp']=pos.delta_pp.abs()>=EFFECT_PP
    pos['volcano']=pos.position.eq('distant')&pos.mark.eq('5mC')
    pos['highlight_A']=pos.volcano & pos.passes_fdr
    pos.to_csv(OUT/'positions.tsv',index=False,sep='\t',float_format='%.12g')
    print('Verified',len(results),'interaction and',len(pos),'component tests.')
    print(pos[pos.passes_fdr][['symbol','position','delta_pp','q','q_joint','q_BY']].to_string(index=False))


if __name__=='__main__':
    run()
