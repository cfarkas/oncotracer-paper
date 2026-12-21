"""Repeat the full family within the public B-ALL versus AML comparison.

This is a sensitivity analysis in a subset of the original profiles. It does
not provide independent replication of the pooled results.
"""
from types import SimpleNamespace

import numpy as np
import pandas as pd

from inputs import META, OUT, OUT8, pool
from contrasts import PUBLIC, LABELS, MARKS, arrays, fitted, init_exact, exact, adjust


def evaluate(r):
    a = arrays(r)[0][:,:,MARKS.index(r.mark)]
    y = a[:,0]-a[:,1]
    return dict(matrix=r.matrix, symbol=r.symbol, design=r.design, track=r.track,
                mark=r.mark, delta_pp=fitted(y, include), p=exact(y),
                near_delta=fitted(a[:,0],include), distant_delta=fitted(a[:,1],include),
                p_near=exact(a[:,0]), p_distant=exact(a[:,1]))


def run():
    global include
    labels = pd.read_table(OUT8/'example_AML_methylation.tsv').drop_duplicates('unit')
    include = PUBLIC & META.unit.isin(labels.loc[labels.group.isin(['B-ALL','AML']),'unit']).to_numpy()
    assert (include & LABELS).sum()==11 and (include & ~LABELS).sum()==25
    nperm = init_exact(include)
    assert nperm == 81820200
    screen = pd.read_table(OUT/'contrasts.tsv')
    rows = [SimpleNamespace(**r) for r in screen.to_dict('records')]
    with pool(28) as workers:
        df = pd.DataFrame(workers.map(evaluate, rows, chunksize=3))
    adjust(df, 'p', '')
    from scipy.stats import false_discovery_control
    df['q_near'],df['q_distant']=np.split(false_discovery_control(np.r_[df.p_near,df.p_distant]),2)
    df.to_csv(OUT/'public_B_ALL.tsv', sep='\t', index=False, float_format='%.12g')
    print('B-ALL versus AML in GSE280090', (df.holm<.05).sum(), 'Holm,', (df.q<.05).sum(), 'BH')
    print(df[screen.q_distant<.05][['symbol','distant_delta','p_distant','q_distant']].to_string(index=False))


if __name__ == '__main__':
    run()
