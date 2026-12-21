"""5mC profiles in matched motif windows for the spatial screen."""
from types import SimpleNamespace
import numpy as np
import pandas as pd
import match_sites as ms
from inputs import META, OUT, TMP, pool
from contrasts import CASES, LABELS, DESIGNS, arrays, fitted


def selected():
    hits = pd.read_table(OUT/'contrasts.tsv')
    return hits.query("q_distant < .05 and mark == '5mC'").sort_values('distant_delta')


def coordinates(row):
    with np.load(TMP/('m_'+row.matrix+'.npz')) as f:
        sites = f[row.track[0]+str(DESIGNS.index(row.design))+'sites']
    assert sites.shape == (row.pairs,2)
    return sites


def profile(row):
    z = coordinates(row)
    result = []
    for offset in range(-1000,1001,200):
        total = ms.query(z+offset).sum(axis=1, dtype='int64')
        count = total[:,:,0]
        values = 100*total[:,:,1]/np.where(count>=50, count, np.nan)
        if offset == 0:
            np.testing.assert_allclose(arrays(row)[0][:,:,0], values)
        for k,label in enumerate(('Near','Distant')):
            v = values[:,k]
            for group,mask in [('ALL',LABELS),('AML',CASES & ~LABELS)]:
                y = v[mask & np.isfinite(v)]
                result.append(dict(matrix=row.matrix, symbol=row.symbol, offset_bp=offset,
                                  position=label, group=group, n=len(y), mean_5mC=y.mean(),
                                  se_5mC=y.std(ddof=1)/np.sqrt(len(y)),
                                  adjusted_all_minus_aml=fitted(v)))
    return result


def run():
    ms.setup()
    with pool(6) as workers:
        records = list(workers.map(profile, [SimpleNamespace(**row) for row in selected().to_dict('records')]))
    d = pd.DataFrame([item for rows in records for item in rows])
    d.to_csv(OUT/'methylation_tracks.tsv', sep='\t', index=False, float_format='%.10g')
    # Retain the paired HES1 measurements from the same profiles for the sensitivity checks.
    # The index retains grouping without putting sample identifiers in the figure.
    lead = next(selected().query("symbol=='HES1'").itertuples())
    v = arrays(lead)[0][CASES,:,0]
    p = META.loc[CASES,['study','tissue','subtype']].copy().reset_index(drop=True)
    p['profile'] = p.index + 1
    p['symbol'] = lead.symbol
    p['boundary'],p['interior'] = v.T
    p['boundary_minus_interior'] = v[:,0]-v[:,1]
    p.to_csv(OUT/'lead_profiles.tsv',sep='\t',index=False,float_format='%.12g')
    print(d.groupby(['group','position']).n.agg(['min','max']))
    print(d.groupby('symbol').mean_5mC.agg(['min','max']))


if __name__=='__main__':
    run()
