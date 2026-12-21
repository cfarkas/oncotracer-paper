"""Project each blood methylome onto two reference contrasts. No patient labels enter fitting."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import rankdata, false_discovery_control as adjust
from references import CACHE, CASES, FIG

sys.path.insert(0, str(FIG/'composition'))
from predict import inputs, test_orders
from prepare import core, OUT as COMPOSITION

OUT = FIG / 'malignant/results'
ROOT = FIG.parent
AXES = ('B-ALL', 'AML')
CUTS = (.15, .20, .25)
MAIN = .20

def save(name, frame):
    OUT.mkdir(exist_ok=True)
    frame.to_csv(OUT/(name+'.tsv'), sep='\t', index=False, float_format='%.14g')

def load(name):
    return pd.read_table(OUT/(name+'.tsv'))

def data():
    m,w,c,a,d = inputs()
    meta = pd.read_table(COMPOSITION/'coverage.tsv')
    for col in m.columns:
        assert np.array_equal(meta[col], m[col])
    m['unit'] = meta.unit.values
    clinic = pd.read_table(ROOT/'analyses/clinical_associations/results/external_clinical.tsv').set_index('sample')
    b = clinic.loc[m.index[16:]]
    assert (b.lineage.replace({'B-ALL':'ALL'}) == m.diagnosis.iloc[16:]).all()
    assert (b.material == m.tissue.iloc[16:]).all()
    m['flow'] = clinic.flow_blasts.reindex(m.index)
    m['aspirate'] = clinic.aspirate_blasts.reindex(m.index).where(m.tissue=='BM')
    m['lib'] = np.where(m.study=='This Study', 'ONT:'+m.index, m.index)
    return m,w,c,a,d

def panels(a):
    """Use the Figure 4 reference range. Also guard against probe-specific offsets in AML."""
    cases = []
    for case in CASES:
        u = np.load(CACHE/(case+'.npz'))
        assert np.array_equal(a['sitekey'], u['key'])
        cases.append(u['beta'])
    r = core.load_references()
    norm = (r['role']=='train') & (r['study']=='GSE63409')
    guard = r['beta'][norm][:, a['ix']]
    blast = a['labels']=='BLAST'
    assert guard.shape[0]==15 and len(set(a['groups'][blast]))==blast.sum()==12
    return {'B-ALL': (np.stack(cases), None), 'AML': (a['mixtures'][blast], guard)}

def marker_panel(atlas, positive, guard, gap=MAIN):
    """Select markers exclusively from references. Do this again in every held-out split."""
    select = np.isfinite(positive).all(0)
    if guard is not None:
        select &= np.isfinite(guard).all(0)
    region = np.flatnonzero(select)
    r = atlas[region]
    low, high = r.min(1), r.max(1)
    if guard is not None:
        low = np.minimum(low, guard[:,region].min(0))
        high = np.maximum(high, guard[:,region].max(0))
    q1, med, q3 = np.quantile(positive[:,region], [.25,.5,.75], axis=0)
    ok = ((q1>high)&(med-high>=gap)) | ((q3<low)&(low-med>=gap))
    ix = region[ok]
    return ix, atlas[ix].mean(1).astype(float), positive[:,ix].mean(0).astype(float)

def slope(x, y):
    """Fit an intercept and slope. Do not clip extrapolations into plausible percentages."""
    xc = x - x.mean()
    return 100 * (y @ xc) / (xc @ xc)

def observed(y, baseline, shift, chrom, rng):
    # A chromosome is resampled as a unit. The intervals describe genomic sensitivity only.
    parts = np.stack([np.bincount(chrom, weights=z, minlength=23)[1:] for z in
                      (np.ones(len(y)), shift, y-baseline, shift**2, shift*(y-baseline))], axis=1)
    a,b,c,d,e = (rng.multinomial(22, [1/22]*22, size=2500) @ parts).T
    estimate = slope(shift,y-baseline)
    lo,hi = np.percentile(100*(e*a-b*c)/(a*d-b*b), [2.5,97.5])
    return estimate,lo,hi

def profiles(m,w,c,a,refs):
    rng = np.random.default_rng(4168)
    rows,markers = [],[]
    for axis,(positive,guard) in refs.items():
        for cut in CUTS:
            ix,b,t = marker_panel(a['ref'],positive,guard,cut)
            delta = t-b
            if cut==MAIN:
                pos = a['sitekey'][ix]
                markers.append(pd.DataFrame(dict(axis=axis, chrom=pos//300000,
                    start=(pos%300000)*1000, background=b, leukemia=t, direction=np.where(delta>0,'higher','lower'))))
            for j, row in enumerate(m.itertuples()):
                n,k = c[j,:2][:,ix]
                use = n>0
                pos = (delta[use]>0).sum()
                neg = use.sum()-pos
                # Regions seen in only one direction cannot estimate a reliable intercept.
                ok = pos>=5 and neg>=5 and use.sum()>=20
                value=lo=hi=with_eb50=np.nan
                if ok:
                    y = k[use]/n[use]
                    value,lo,hi = observed(y,b[use],delta[use],a['chrom'][ix[use]],rng)
                    bg = a['ref'][ix[use]] @ w.values[j]
                    with_eb50 = slope(t[use]-bg,y-bg)
                rows.append(dict(unit=row.unit,library=row.lib,study=row.study,diagnosis=row.diagnosis,
                    material=row.tissue,flow=row.flow,aspirate=row.aspirate,axis=axis,gap=cut,
                    total=len(ix),higher=pos,lower=neg,usable=ok,score=value,chrom_low=lo,chrom_high=hi,
                    eb50_background=with_eb50))
    scores = pd.DataFrame(rows)
    save('profiles',scores)
    save('markers',pd.concat(markers))
    catalog = pd.read_table(ROOT/'Fig1/source_data/library_metadata.tsv')[['library_id','collection']]
    catalog['status'] = np.where(catalog.collection=='ONT','CNS tissue outside blood atlas','Conventional sequencing without methylation')
    r = scores[(scores.study=='This Study')&(scores.gap==MAIN)]
    details = r.pivot(index='library',columns='axis',values='score').rename(columns={'B-ALL':'B-ALL index','AML':'AML index'})
    catalog = catalog.join(details,on='library_id',validate='1:1')
    catalog.loc[catalog.library_id.isin(details.index),'status']='Blood reference scores only'
    catalog['purity_established']=False
    assert len(catalog)==64 and len(details)==16
    save('inventory',catalog)
    return scores

def centered(x,groups):
    v = np.array(x,dtype=float,copy=True)
    for g in np.unique(groups):
        z = groups==g
        v[z] -= v[z].mean(axis=0)
    return v

def association(x,y,group,rng,mc=99999):
    """Partial Spearman correlation. Preserve sample type and any other strata in every shuffle."""
    a = centered(rankdata(x),group)
    b = centered(rankdata(y,axis=0),group)
    a /= np.linalg.norm(a)
    b /= np.linalg.norm(b,axis=0)
    rho = a @ b
    perm,add = test_orders(group,rng,mc=mc)
    count = np.zeros(len(rho),dtype=int)
    for chunk in np.array_split(perm,1+len(perm)//3000):
        count += (np.abs(a[chunk] @ b) >= np.abs(rho)-1e-10).sum(0)
    return rho,(count+add)/(len(perm)+add),len(perm),bool(add)

def clinical(scores):
    rng=np.random.default_rng(14085)
    rows=[]
    for axis,diag in zip(AXES,['ALL','AML']):
        for cut in CUTS:
            for measure in ['flow','aspirate']:
                for field in ['score','eb50_background']:
                    u=scores[(scores.axis==axis)&(scores.gap==cut)&(scores.diagnosis==diag)].dropna(subset=[measure,field])
                    x=u[measure].to_numpy()
                    y=u[field].to_numpy()
                    grp=u.material.to_numpy()
                    rho,p,n,mc=association(x,y[:,None],grp,rng)
                    boots=[]
                    for g in np.unique(grp):
                        sel=np.flatnonzero(grp==g)
                        boots.append(rng.choice(sel,(5000,len(sel))))
                    ids=np.column_stack(boots)
                    def transform(a):
                        mat=rankdata(a[ids],axis=1)
                        for g in np.unique(grp):
                            z=grp[ids[0]]==g
                            mat[:,z]-=mat[:,z].mean(1,keepdims=True)
                        return mat/np.maximum(np.linalg.norm(mat,axis=1,keepdims=True),1e-12)
                    lo,hi=np.percentile((transform(x)*transform(y)).sum(1),[2.5,97.5])
                    rows.append(dict(axis=axis,gap=cut,estimate=field,measure=measure,n=len(u),rho=rho[0],low=lo,high=hi,
                      p=p[0],permutations=n,monte_carlo=mc,primary=measure=='flow' and cut==MAIN and field=='score'))
    r=pd.DataFrame(rows)
    r['q_all']=adjust(r.p)
    r.loc[r.primary,'q_pair']=adjust(r.loc[r.primary,'p'])
    save('clinical',r)
    print(r.query("primary").to_string(index=False))

if __name__=='__main__':
    m,w,c,a,d=data()
    refs=panels(a)
    scores=profiles(m,w,c,a,refs)
    clinical(scores)

