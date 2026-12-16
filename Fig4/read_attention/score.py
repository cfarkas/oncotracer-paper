"""Recompute cell detection and fraction errors from paired out-of-sample predictions."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from prepare_patterns import HERE, FIG, write_json
import blood_ensembles as ensembles
import reference_refit

OLD=FIG/'blood_strategies/run_20261128'
VAE=FIG/'blood_strategies/adult_bulk_vae/run_20261201'
FULL='Blood · 17 states'
PILOTS={'Blood':'Blood · 7 types','CNS':'CNS · 2 types','Native':'Cortex · 2 neuronal subtypes'}
EXTERNAL='GSE35069_independent_study'
UNSEEN='GSE184269_unseen_donors'
OUTER=[f'outer_fold{i}' for i in (1,2,3)]
DEFAULT='encoder_decoder'
CONTROLS=['NNLS_same_pool','NNLS_incumbent']
POLICY=json.loads((HERE/'cohort_policy.json').read_text())
CONSENSUS=POLICY['blood']['candidate']


def blood_consensus(predictions):
    weights=POLICY['blood']['components']
    if len(weights)!=2 or any(w<=0 for w in weights.values()) or not np.isclose(sum(weights.values()),1):
        raise ValueError('Blood consensus weights must be positive and sum to one')
    return ensembles.blend(predictions,weights)


def rate(a,b):
    a,b=np.broadcast_arrays(a,b)
    return np.divide(a,b,out=np.full(a.shape,np.nan),where=b>0)


def metrics(y,p,classes):
    y=np.asarray(y,dtype=float); p=np.asarray(p,dtype=float)
    valid=np.isfinite(p).all(1)
    if not np.isfinite(y).all() or not np.allclose(y.sum(1),1,atol=2.e-5):
        raise ValueError('Invalid known mixture')
    if valid.any() and (np.min(p[valid])< -1.e-6 or not np.allclose(p[valid].sum(1),1,atol=2.e-5)):
        raise ValueError('Invalid estimated composition')
    positive=y>=.05
    detected=(p>=.05)&valid[:,None]
    tp=(detected&positive).sum(0); fp=(detected&~positive).sum(0); fn=(~detected&positive).sum(0)
    f1=rate(2*tp,2*tp+fp+fn); f1[positive.sum(0)==0]=np.nan
    precision=rate(tp,tp+fp); recall=rate(tp,tp+fn)
    # Use the original absent-type definition for the published false-positive safeguard.
    absent=(y==0)&valid[:,None]
    old_fpr=rate(((p>.05)&absent).sum(0),absent.sum(0))
    tv=np.where(valid,50*np.abs(p-y).sum(1),100)
    rows=[dict(cell_type=c,positives=int(positive[:,i].sum()),true_positive=int(tp[i]),false_positive=int(fp[i]),
               false_negative=int(fn[i]),true_negative=int(len(y)-tp[i]-fp[i]-fn[i]),precision=precision[i],
               recall=recall[i],f1=f1[i],absent_FPR=old_fpr[i],
               assessed_fraction_MAE_pp=100*np.abs(y[valid,i]-p[valid,i]).mean() if valid.any() else np.nan)
          for i,c in enumerate(classes)]
    with_pos=positive.any(0)
    prec_for_macro=np.nan_to_num(precision[with_pos],nan=0.)
    summary=dict(mixtures=len(y),assessable=int(valid.sum()),assessment_rate=valid.mean(),
                 classes_tested=len(classes),classes_with_positives=int(with_pos.sum()),
                 macro_f1=np.nanmean(f1),macro_precision=prec_for_macro.mean(),macro_recall=np.nanmean(recall),
                 micro_f1=rate(2*tp.sum(),2*tp.sum()+fp.sum()+fn.sum()).item(),
                 mean_TV_pp=tv.mean(),median_TV_pp=np.median(tv),absent_FPR_pct=100*np.nanmean(old_fpr))
    return summary,rows


def blood_result(relative, refit_run=None):
    return reference_refit.result_path(OLD/relative) if refit_run is None else refit_run/relative


def old_set(part,name,refit_run=None):
    path=blood_result(f'predictions/{part}__{name}__read.npz',refit_run)
    with np.load(path) as old,np.load(VAE/'predictions'/f'{part}__{name}.npz') as ext, np.load(VAE/'upstream_methylvi'/part/(name+'.npz')) as upstream:
        y,classes=old['y'],old['classes']
        for x in [ext,upstream]:
            assert np.array_equal(classes,x['classes']) and np.array_equal(old['mask'],x['mask'])
            assert np.allclose(y,x['y' if x is ext else 'truth'],atol=1.e-7)
        p={k[5:]:old[k].copy() for k in old.files if k.startswith('pred_')}
        p['NNLS_incumbent'][((y>1.e-8)&~old['supported_NNLS_incumbent']).any(1)]=np.nan
        for m in ['bulk_vae','adult_bulk_vae']: p[m]=ext['pred_'+m]
        p['upstream_methylvi']=upstream['fractions']
        p[CONSENSUS]=blood_consensus(p)
        ensembles.add_blends(p,part,None if refit_run is None else refit_run/'ensemble_calibration')
        return y,classes,p


def historical(refit_run=None):
    summaries=[]; cells=[]; pool=[]
    for name in OUTER+[EXTERNAL,UNSEEN,'outer_pooled']:
        if name=='outer_pooled':
            y=np.concatenate([o[0] for o in pool]);classes=pool[0][1]
            pred={k:np.concatenate([o[2][k] for o in pool]) for k in pool[0][2]}
        else:
            y,classes,pred=old_set(name if name in OUTER else 'final',name,refit_run)
            if name in OUTER: pool.append((y,classes,pred))
        for m,p in pred.items():
            result,types=metrics(y,p,classes)
            key=dict(panel=FULL,partition=name,method=m,seed='frozen')
            summaries.append(dict(**key,**result));cells.extend(dict(**key,**row) for row in types)
    _,_,pred=clinical_predictions(refit_run)
    clinical={m:bool(np.isfinite(x).all() and (x>=-1.e-8).all() and np.allclose(x.sum(1),1,atol=2.e-5))
              for m,x in pred.items()}
    return summaries,cells,clinical


def clinical_predictions(refit_run=None):
    inputs=json.loads(blood_result('provenance/inputs.json',refit_run).read_text())
    with np.load(inputs['patients']['path']) as patients:
        inventory=patients['samples'].astype(str)
    files=[blood_result('predictions/final__clinical__measured.npz',refit_run),VAE/'predictions/final__clinical.npz',
           VAE/'upstream_methylvi/final/clinical.npz']
    with np.load(files[0]) as z:
        mask=z['mask'];classes=z['classes']
        pred={k[5:]: z[k] for k in z.files if k.startswith('pred_')}
    if set(mask)!=set(range(len(inventory))) or len(mask)!=len(inventory) or list(classes)!=inputs['classes']:
        raise ValueError('Clinical sample or reference-state ordering differs from the benchmark')
    for file in files[1:]:
        with np.load(file) as z:
            if not np.array_equal(classes,z['classes']) or not np.array_equal(mask,z['mask']):
                raise ValueError('Mismatched clinical samples or states in '+str(file))
            if 'fractions' in z:pred['upstream_methylvi']=z['fractions']
            else:
                for m in ['bulk_vae','adult_bulk_vae']:pred[m]=z['pred_'+m]
    pred[CONSENSUS]=blood_consensus(pred)
    ensembles.add_blends(pred,"final",None if refit_run is None else refit_run/'ensemble_calibration')
    if any(x.shape!=(len(mask),len(classes)) for x in pred.values()):raise ValueError('Clinical prediction shape')
    return inventory[mask],classes,pred


def selection(rows,clinical):
    by={(r['partition'],r['method']):r for r in rows}
    def score(s,m,k):return by[s,m][k]
    def less(m,part,field,controls):
        return all(score(part,m,field)<score(part,c,field) for c in controls)
    choices=[]
    for method in sorted(clinical):
        pooled='outer_pooled'
        gates=dict(pooled_mean=less(method,pooled,'mean_TV_pp',CONTROLS),
                   pooled_median=less(method,pooled,'median_TV_pp',CONTROLS),
                   each_fold=all(less(method,f,'mean_TV_pp',CONTROLS) for f in OUTER),
                   absent_FPR=all(score(pooled,method,'absent_FPR_pct')<=score(pooled,c,'absent_FPR_pct')+1 for c in CONTROLS),
                   external_error=less(method,EXTERNAL,'mean_TV_pp',CONTROLS),clinical=clinical[method],
                   pooled_improvement=less(method,pooled,'mean_TV_pp',[DEFAULT]),
                   independent_improvement=less(method,EXTERNAL,'mean_TV_pp',[DEFAULT]),
                   pooled_detection=score(pooled,method,'macro_f1')>=score(pooled,DEFAULT,'macro_f1')-.01,
                   independent_detection=score(EXTERNAL,method,'macro_f1')>=score(EXTERNAL,DEFAULT,'macro_f1')-.01)
        if method != CONSENSUS:
            for part,label in [(pooled,'pooled'),(EXTERNAL,'study')]:
                gates[label+'_gain_vs_consensus']=less(method,part,'mean_TV_pp',[CONSENSUS])
                gates[label+'_f1_vs_consensus']=score(part,method,'macro_f1')>=score(part,CONSENSUS,'macro_f1')-.01
        choices.append(dict(method=method,eligible=all(gates.values()),gates={k:bool(v) for k,v in gates.items()}))
    candidates=[c['method'] for c in choices if c['eligible']]
    adopted=min(candidates,key=lambda m:(score(EXTERNAL,m,'mean_TV_pp'),score('outer_pooled',m,'mean_TV_pp'))) if candidates else CONSENSUS
    return dict(blood=adopted,candidates=choices,
                molecular_panel_replacement=False,clinical_ground_truth=False)


def focused(domain):
    saved=[]
    for i in (1,2,3):
        z=np.load(HERE/'predictions'/f'{domain}_fold{i}.npz')
        saved.append({k:z[k] for k in z.files})
        z.close()
    methods=[k for k in saved[0] if k not in ('truth','classes','regions','seed')]
    out=[];types=[]
    for name,parts in [(f'outer_fold{i}',[p]) for i,p in enumerate(saved,1)]+[('outer_pooled',saved)]:
        y=np.concatenate([p['truth'] for p in parts]);classes=parts[0]['classes']
        assert all(np.array_equal(p['classes'],classes) for p in parts)
        for m in methods:
            p0=parts[0][m]
            seeds=parts[0]['seed'] if p0.ndim==3 else ['NNLS']
            for j,s in enumerate(seeds):
                p=np.concatenate([p[m][j] if p0.ndim==3 else p[m] for p in parts])
                a,b=metrics(y,p,classes)
                key=dict(panel=PILOTS[domain],partition=name,method=m,seed=str(s))
                out.append(dict(**key,**a));types.extend(dict(**key,**r) for r in b)
    return out,types


def aggregate(rows):
    df=pd.DataFrame(rows)
    keys=['panel','partition','method']
    ag=df.groupby(keys,sort=False)
    summary=ag[[c for c in df if c not in keys+['seed']]].mean()
    summary['seed_runs']=ag.size()
    for k in ['macro_f1','mean_TV_pp']:
        summary[k+'_seed_min']=ag[k].min()
        summary[k+'_seed_max']=ag[k].max()
    return summary.reset_index()


def build(domains):
    s,c,clinical=historical()
    decision=selection(s,clinical)
    for domain in domains:
        rows,types=focused(domain);s.extend(rows);c.extend(types)
    base=FIG/'cns_fine/source_data'
    brain=json.loads((base/'nnls_selection.json').read_text())
    for panel in POLICY['CNS']['references']:
        with np.load(base/(panel+'_benchmark.npz')) as data:
            for stage in ('development','evaluation'):
                for m in brain['candidates']:
                    stats,types=metrics(data[stage+'_truth'],data[stage+'_'+m],data['classes'])
                    key=dict(panel='CNS · '+panel,partition='within_atlas_'+stage,method=m,seed=str(brain[stage+'_seed']))
                    s.append(dict(**key,**stats));c.extend(dict(**key,**r) for r in types)
    decision.update(CNS=brain['method'],CNS_development_mean_TV_pp=brain['development_mean_TV_pp'],
                    routing_field=POLICY['routing_field'],blood_consensus_weights=POLICY['blood']['components'],
                    selected_blood_weights=ensembles.fitted('final')[0].get(decision['blood'],
                        POLICY['blood']['components'] if decision['blood']==CONSENSUS else {decision['blood']:1.}),
                    blood_rule=ensembles.PROTOCOL['selection'],CNS_rule=brain['selection'],
                    blood_reporting_partition=UNSEEN,clinical_accuracy_validated=False)
    return aggregate(s),pd.DataFrame(s),pd.DataFrame(c),decision


def clinical_outputs(decision):
    sys.path.insert(0,str(FIG/'scripts'))
    from publication_sources import resolve_sources
    sources,_=resolve_sources(FIG.parent)
    registry=pd.read_csv(sources['library_inventory'],sep='\t').set_index('sample',verify_integrity=True)
    samples,classes,p=clinical_predictions()
    addition=FIG.parent/'run_settings/ont_nov2026_pool/state/blood_application/predictions.npz'
    required={'encoder_decoder','BRM','NNLS_reproducible','adult_bulk_vae',CONSENSUS,decision['blood']}
    missing=set(registry[registry.domain=='blood'].index)-set(samples)
    if missing:
        with np.load(addition) as z:
            new=z['samples'].astype(str)
            if set(new)!=missing or len(new)!=len(missing) or not np.array_equal(z['classes'],classes):
                raise ValueError('November blood observations are missing or duplicated')
            for m in required:
                p[m]=np.concatenate([p[m],z['pred_'+m]])
        samples=np.concatenate([samples,new])
    if set(samples)!=set(registry[registry.domain=='blood'].index):raise ValueError('Blood cohort identity')
    items=[dict(sample=s,cell_type=c,encoder_fraction=p['encoder_decoder'][i,j],bayesian_fraction=p['BRM'][i,j],
                marker_nnls_fraction=p['NNLS_reproducible'][i,j],adult_vae_fraction=p['adult_bulk_vae'][i,j],
                consensus_fraction=p[CONSENSUS][i,j],selected_fraction=p[decision['blood']][i,j],method=decision['blood'])
           for i,s in enumerate(samples) for j,c in enumerate(classes)]
    brain=FIG/'cns_fine/source_data'
    cns={panel:pd.read_csv(brain/f,sep='\t').groupby('sample').assessable.all().to_dict()
         for panel,f in [('Tian7','tian_projections.tsv'),('Zhou38','clinical_projections.tsv')]}
    routes=[]
    for sample,row in registry.iterrows():
        domain=row[decision['routing_field']]
        if domain=='blood':panels={'Blood17':np.isfinite(p[decision[domain]][np.flatnonzero(samples==sample)[0]]).all()}
        elif domain=='CNS':panels={k:d[sample] for k,d in cns.items()}
        else:raise ValueError('Unrecognized specimen domain '+str(domain))
        for panel,assessed in panels.items():
            routes.append(dict(sample=sample,domain=domain,atlas=panel,method=decision[domain],assessable=bool(assessed),
                               analysis_modbam=row.get('analysis_modbam',row.bam)))
    return pd.DataFrame(items),pd.DataFrame(routes)


def training_history():
    """Export measured epochs in their original units without interpolating missing traces."""
    frames=[]
    for p in sorted((HERE/'source_data').glob('*_curves.tsv')):
        g=pd.read_csv(p,sep='\t').rename(columns={'tissue':'panel','fold':'partition','validation_TV_pp':'development_TV_pp'})
        g['panel']=g['panel'].map(PILOTS);g['stage']='fit';g['source']=str(p.relative_to(FIG.parent))
        g['partition']='outer_fold'+g['partition'].astype(str);g['seed']=g['seed'].astype(str)
        frames.append(g)
    p=reference_refit.result_path(OLD/'source_data/encoder_decoder_training.tsv')
    g=pd.read_csv(p,sep='\t').rename(columns={'variant':'method','validation_mean_TV_pp':'development_TV_pp'})
    g['source']=str(p.relative_to(FIG.parent));g['panel']=FULL;g['seed']='frozen'
    frames.append(g)
    for p in sorted((VAE/'models').glob('*/*/fit.json')):
        loss=json.loads(p.read_text())['history']
        frames.append(pd.DataFrame(dict(panel=FULL,partition=p.parents[1].name,method=p.parent.name,
                      seed='frozen',stage='fit',epoch=np.arange(1,len(loss)+1),training_loss=loss,
                      source=str(p.relative_to(FIG.parent)))))
    cols=['panel','partition','method','seed','stage','epoch','training_loss','train_cross_entropy',
          'train_reconstruction','training_TV_pp','development_TV_pp','source']
    return pd.concat(frames,ignore_index=True)[cols]


def ensemble_evidence():
    weights=[]
    for part in OUTER+['final']:
        fits,count=ensembles.fitted(part)
        for method,members in fits.items():
            for component,weight in members.items():
                weights.append(dict(partition=part,method=method,component=component,weight=weight,
                                    calibration_mixtures=count))
    scores=[]
    outer=[]
    for name in OUTER+[EXTERNAL,UNSEEN,'outer_pooled']:
        if name=='outer_pooled':
            y=np.concatenate([a[0] for a in outer])
            pred={m:np.concatenate([a[1][m] for a in outer]) for m in list(ensembles.CANDIDATES)+[CONSENSUS]}
            masks=np.concatenate([a[2] for a in outer])
        else:
            part=name if name in OUTER else 'final'
            y,classes,pred=old_set(part,name)
            with np.load(reference_refit.result_path(OLD/'predictions'/f'{part}__{name}__read.npz')) as data:masks=data['mask']
            if name in OUTER:outer.append((y,pred,masks))
        mask_ids=np.unique(masks)
        draws=np.random.default_rng(ensembles.PROTOCOL['seed']).choice(len(mask_ids),(5000,len(mask_ids)))
        def errors(p):
            return np.where(np.isfinite(p).all(1),50*np.abs(p-y).sum(1),100.)
        base=errors(pred[CONSENSUS])
        for m in [CONSENSUS,*ensembles.CANDIDATES]:
            tv=errors(pred[m]);delta=tv-base
            sums=np.array([delta[masks==v].sum() for v in mask_ids])
            counts=np.array([(masks==v).sum() for v in mask_ids])
            lb,ub=np.quantile(sums[draws].sum(1)/counts[draws].sum(1),[.025,.975])
            summary,_=metrics(y,pred[m],classes)
            scores.append(dict(partition=name,method=m,mixtures=len(y),macro_f1=summary['macro_f1'],
                               mean_TV_pp=tv.mean(),mean_TV_change_pp=delta.mean(),mask_CI_low_pp=lb,mask_CI_high_pp=ub))
    return pd.DataFrame(weights),pd.DataFrame(scores)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--historical-only',action='store_true')
    args=parser.parse_args()
    if args.historical_only:
        a,b,avail=historical()
        d=selection(a,avail); print(d['blood']);print(pd.DataFrame(a).query("partition=='GSE35069_independent_study'")[['method','macro_f1','mean_TV_pp']].to_string(index=False));return
    summary,by_seed,by_class,decision=build(['Blood','CNS','Native'])
    clinical,routes=clinical_outputs(decision)
    weights,comparisons=ensemble_evidence()
    for df,file in [(weights,'blood_ensemble_weights'),(comparisons,'blood_ensemble_scores'),(summary,'performance'),(by_seed,'performance_by_seed'),(by_class,'per_type'),
                    (training_history(),'training_history'),(clinical,'blood_clinical_consensus'),(routes,'cohort_assignments')]:
        target=HERE/'source_data'/(file+'.tsv')
        tmp=target.with_suffix('.tmp')
        df.to_csv(tmp,sep='\t',index=False,float_format='%.12g')
        if target.exists() and tmp.read_bytes()==target.read_bytes():tmp.unlink()
        else:tmp.replace(target)
    receipt=HERE/'source_data/decision.json'
    if not receipt.exists() or json.loads(receipt.read_text())!=decision:
        write_json(receipt,decision)


if __name__=='__main__':main()
