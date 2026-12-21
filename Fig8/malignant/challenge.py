"""Hold out whole leukemic sources before choosing markers. Re-use only library depth maps."""
import numpy as np
import pandas as pd
from references import CACHE
from score import data, panels, marker_panel, slope, save, AXES

def holdouts(axis):
    if axis == 'B-ALL':
        # Separate the two source sets, including all three Canadian cases in the same fold.
        return [np.arange(3), np.arange(3,6)]
    return [np.array([j]) for j in range(12)]

def mixtures(a,c,refs):
    rng=np.random.default_rng(863008)
    negative=(a['roles']=='unseen_donor_check')&(a['labels']!='')
    donors=np.unique(a['groups'][negative])
    normal=[a['mixtures'][negative & (a['groups']==g)] for g in donors]
    assert len(normal)==6 and all(len(t)==5 for t in normal)
    levels=np.arange(0,1.01,.25)
    tests=[]
    for axis,(positive,guard) in refs.items():
        for leave in holdouts(axis):
            train=np.delete(positive,leave,axis=0)
            ix,base,mal=marker_panel(a['ref'],train,guard)
            for j in leave:
                for donor,background in enumerate(normal):
                    # Same normal mixture across fraction levels within a donor pair.
                    norm=rng.dirichlet(np.ones(5))@background[:,ix]
                    source=positive[j,ix]
                    for pattern,n in enumerate(c[:16,0,:][:,ix]):
                        ok=(n>0)&np.isfinite(norm)&np.isfinite(source)
                        delta=mal[ok]-base[ok]
                        usable=ok.sum()>=20 and min(sum(delta>0),sum(delta<0))>=5
                        estimated=np.full(len(levels),np.nan)
                        if usable:
                            beta=norm[ok]+levels[:,None]*(source[ok]-norm[ok])
                            simulated=rng.binomial(n[ok],np.clip(beta,0,1))/n[ok]
                            estimated=slope(delta,simulated-base[ok])
                        for f,y in zip(levels,estimated):
                            tests.append(dict(axis=axis,held_out=j+1,normal=donor+1,coverage='L%02d'%(pattern+1),
                                trained=len(train),windows=len(ix),observed=ok.sum(),input=100*f,score=y,
                                abs_error=abs(y-100*f)))
    detail=pd.DataFrame(tests)
    save('dilutions',detail)
    # Donors recur across depths, so these ranges are descriptive and do not imply independent trials.
    med=detail.groupby(['axis','held_out','input'],as_index=False).agg(
        score=('score','median'),mae=('abs_error','mean'),usable=('score','count'),attempted=('score','size'))
    save('recovery',med)
    print(detail.groupby(['axis','input']).agg(n=('score','count'),median=('score','median'),
          mae=('abs_error','mean')).round(2))
    print(detail.groupby('axis').abs_error.mean())

def reference_challenge(a,refs):
    z=np.load(CACHE/'GSE58477.npz')
    assert np.array_equal(a['ix'], z['key'])
    rows=[]
    for axis,(positive,guard) in refs.items():
        ix,base,mal=marker_panel(a['ref'],positive,guard)
        for j,(profile,label) in enumerate(zip(z['beta'],z['labels'])):
            ok=np.isfinite(profile[ix])
            value=slope((mal-base)[ok],profile[ix[ok]]-base[ok])
            rows.append(dict(axis=axis,study='GSE58477',array=j+1,source=label,observed=ok.sum(),score=value))
    challenge=pd.DataFrame(rows)
    save('marrow',challenge)
    print(challenge.groupby(['axis','source']).score.agg(['count','median','min','max']).round(1))

if __name__=='__main__':
    m,w,c,a,d=data()
    refs=panels(a)
    mixtures(a,c,refs)
    reference_challenge(a,refs)

