"""Apply the saved comparison rule to the paired observations and export auditable scores."""
from pathlib import Path
import numpy as np
from observations import core, OUT, ORIGINAL, bench
from model import load

CANDIDATES=['bulk_vae','adult_bulk_vae']
CONTROLS=['encoder_decoder','NNLS_reproducible','NNLS_same_pool','NNLS_incumbent']


def summarize(d, name, method):
    y,p=d['y'],d['pred_'+method].copy()
    valid=np.isfinite(p).all(1)
    if method=='NNLS_incumbent':
        valid &= ~((y>1.e-8)&~d['supported_NNLS_incumbent']).any(1)
    error=np.where(valid,np.abs(np.nan_to_num(p)-y).sum(1)/2,1)
    # The published benchmark computes per-type rates on globally assessable mixtures.
    p[~valid]=np.nan
    absent=(y==0)&valid[:,None]
    rates=np.divide(((p>.05)&absent).sum(0),absent.sum(0),out=np.full(y.shape[1],np.nan),where=absent.sum(0)>0)
    row=dict(partition=name,method=method,attempts=len(y),assessable=int(valid.sum()),mean_TV_pp=100*error.mean(),
             median_TV_pp=100*np.median(error),macro_FPR_pct=100*np.nanmean(rates))
    cells=[]
    for k,cell in enumerate(d['classes']):
        pos=(y[:,k]>0)&valid
        cells.append(dict(partition=name,method=method,cell_type=cell,positive_cases=int(pos.sum()),absent_cases=int(absent[:,k].sum()),
                          positive_MAE_pp=100*np.abs(p[pos,k]-y[pos,k]).mean() if pos.any() else '',
                          absent_FPR_pct=rates[k]*100 if np.isfinite(rates[k]) else ''))
    if method in CANDIDATES:
        for flag,key in [('raw_','raw'),('','calibrated')]:
            lo,hi=d[flag+'low_'+method],d[flag+'high_'+method]
            domain=np.broadcast_to(valid[:,None],y.shape)
            for tol,metric in [(0.,'exact'),(.005,'published_tolerance')]:
                hit=(lo-tol<=y)&(y<=hi+tol)
                row[f'{key}_{metric}_coverage_pct']=100*hit[domain].mean()
                row[f'{key}_{metric}_coverage_present_pct']=100*hit[domain&(y>0)].mean()
            row[f'{key}_mean_width_pp']=100*(hi-lo)[domain].mean()
    return row,cells,error


def main():
    rule=core.load_json(OUT/'decision_rule.json')
    assert rule['policy']['primary_candidate']=='adult_bulk_vae'
    for x in core.load_json(OUT/'frozen_models.json')['frozen']:core.verify(x)
    pred=sorted((OUT/'predictions').glob('*.npz'))
    assert len(pred)==6
    sets={p.stem.split('__')[-1]:load(p) for p in pred}
    outer=[sets[f'outer_fold{i}'] for i in (1,2,3)]
    # Incumbent support differs by fold, encode its casewise assessment explicitly for pooling.
    patched=[]
    for d in outer:
        q=dict(d);q['pred_NNLS_incumbent']=q['pred_NNLS_incumbent'].copy()
        q['pred_NNLS_incumbent'][((q['y']>1e-8)&~q['supported_NNLS_incumbent']).any(1)]=np.nan
        patched.append(q)
    pooled={k:np.concatenate([d[k] for d in patched]) for k in patched[0] if k not in ('classes','support','supported_NNLS_incumbent')}
    pooled.update(classes=outer[0]['classes'],supported_NNLS_incumbent=np.ones_like(outer[0]['support'],dtype=bool))
    sets['outer_pooled']=pooled
    # Original published numbers are independently recalculated before scoring the extension.
    old={(r['partition'],r['method']):r for r in core.read_tsv(ORIGINAL/'source_data/strategy_summary.tsv') if r['regime']=='read'}
    table=[];cell_table=[];errors={}
    for key,d in sets.items():
        if key=='clinical': continue
        for method in CONTROLS+CANDIDATES:
            row,cells,err=summarize(d,key,method);table.append(row);cell_table+=cells
            errors[key,method]=err
            if method in CONTROLS:
                ref=old[key,method]
                for col in ('mean_TV_pp','median_TV_pp','macro_FPR_pct'):
                    if not np.isclose(float(ref[col]),row[col],atol=.001):
                        raise ValueError((key,method,col,ref[col],row[col]))
    columns=list(dict.fromkeys(k for row in table for k in row))
    core.write_tsv(OUT/'performance.tsv',table,columns)
    core.write_tsv(OUT/'cell_type_performance.tsv',cell_table)
    clinical=sets['clinical']
    c=core.load_patients()
    clinical_rows=[]
    for j,s in enumerate(c['samples']):
        for k,cell in enumerate(clinical['classes']):
            for method in ['encoder_decoder',*CANDIDATES]:
                val=clinical['pred_'+method][j,k]
                clinical_rows.append(dict(sample=s,cell_type=cell,method=method,fraction=val,low90=clinical['low_'+method][j,k] if method in CANDIDATES else '',
                    high90=clinical['high_'+method][j,k] if method in CANDIDATES else '',clinical_accuracy_validated=False))
    core.write_tsv(OUT/'clinical_projections.tsv',clinical_rows)
    scores={(r['partition'],r['method']):r for r in table}
    gates={}
    formal=['encoder_decoder','NNLS_incumbent','NNLS_same_pool']
    candidate='adult_bulk_vae'
    for measure in ('mean_TV_pp','median_TV_pp'):
        gates['outer_pooled_'+measure]=all(scores['outer_pooled',candidate][measure]<scores['outer_pooled',m][measure] for m in formal)
    gates['each_outer_fold']=all(scores[f'outer_fold{i}',candidate]['mean_TV_pp']<scores[f'outer_fold{i}',m]['mean_TV_pp'] for i in (1,2,3) for m in formal)
    gates['macro_absent_FPR']=all(scores['outer_pooled',candidate]['macro_FPR_pct']<=scores['outer_pooled',m]['macro_FPR_pct']+1 for m in formal)
    gates['independent_GSE35069']=all(scores['GSE35069_independent_study',candidate]['mean_TV_pp']<scores['GSE35069_independent_study',m]['mean_TV_pp'] for m in formal)
    cp=clinical['pred_'+candidate]
    gates['all_clinical_assessable']=bool(cp.shape==(12,17) and np.isfinite(cp).all() and np.all(cp>=0) and np.allclose(cp.sum(1),1,atol=1e-5))
    rng=np.random.default_rng(20261201);boot=[]
    for method in ['encoder_decoder','bulk_vae','NNLS_reproducible']:
        groups=[]
        for i,d in enumerate(outer,1):
            diff=errors[f'outer_fold{i}',candidate]-errors[f'outer_fold{i}',method]
            groups.append([diff[d['mask']==j].mean() for j in range(12)])
        arr=np.asarray(groups)*100
        dist=np.stack([arr[i][rng.integers(0,12,(2000,12))].mean(1) for i in range(3)]).mean(0)
        boot.append(dict(comparator=method,mean_difference_pp=arr.mean(),low95=np.quantile(dist,.025),high95=np.quantile(dist,.975),sampling_unit='coverage mask within outer fold'))
    core.write_tsv(OUT/'paired_differences.tsv',boot)
    paths=[OUT/f for f in ('performance.tsv','cell_type_performance.tsv','clinical_projections.tsv','paired_differences.tsv')]
    result=dict(candidate=candidate,promote=all(gates.values()),gates=gates,checks=['All paired baseline metrics matched the frozen benchmark',
        'All six data sets match their reference mixture identities, coverage masks and encoder predictions'],rule=core.stamp(OUT/'decision_rule.json'),
        frozen_models=core.stamp(OUT/'frozen_models.json'),predictions=[core.stamp(p) for p in pred],outputs=[core.stamp(p) for p in paths],
        evaluator=core.stamp(__file__),updated=core.now(),clinical_accuracy_validated=False)
    core.write_json(OUT/'decision.json',result)
    print('Promotion:',result['promote'],gates)
    for r in table:
        if r['partition'] in ('outer_pooled','GSE35069_independent_study','GSE184269_unseen_donors') and r['method'] in ['encoder_decoder',*CANDIDATES]:print(r['partition'],r['method'],round(r['mean_TV_pp'],2),round(r['macro_FPR_pct'],2))
if __name__=='__main__':main()
