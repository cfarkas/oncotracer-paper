#!/usr/bin/env python
"""Validate the original benchmark, donor splits, chemistry, scores and the illustrated supplement."""
import argparse
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
import pysam
from PIL import Image
from sklearn.metrics import f1_score

import historical_checks as hist
from method_art import SHORT

HERE=Path(__file__).resolve()
PAPER=HERE.parents[2]
sys.path.insert(0,str(PAPER/'Fig4/read_attention'))
import score
from prepare_patterns import read_table
from benchmark_figures import ACRONYMS


def historical(check,run):
    hist.native_evidence(check)
    rule,decision=hist.frozen_rule(check,run)
    data=run/'source_data'
    summary=check.table(data/'strategy_summary.tsv')
    mixtures=check.table(data/'heldout_mixtures.tsv')
    hist.decision_reproduced(check,rule,decision,summary,check.table(data/'clinical_projections.tsv'))
    hist.summary_reproduced(check,summary,mixtures)
    hist.bootstraps_reproduced(check,mixtures,check.table(data/'paired_bootstrap.tsv'),
                               check.table(data/'posthoc_paired_bootstrap.tsv'),list(rule['comparators'])+list(rule['candidates']),decision['adopted'])
    return summary,decision


def patterns(check,root):
    inp=root/'inputs';cache=inp/'patterns'
    rows=read_table(inp/'molecule_sources.tsv'); windows=read_table(inp/'windows.tsv')
    for f in [inp/'molecule_sources.tsv',inp/'windows.tsv',inp/'Loyfer_supplementary_tables.xlsx',inp/'GSE186458_family.soft.gz']:
        check.source(f)
    for r in rows:
        sid=r['sample'];receipt=check.json(cache/(sid+'.json'))
        a=np.load(cache/(sid+'.npz'))['reads']
        check('Measured CpG patterns and multiplicities '+sid,
              check.source(cache/(sid+'.npz'))['sha256']==receipt['sha256'] and len(a)==receipt['stored_molecules']
              and a.shape[1]==3 and (a[:,1]!=0).all() and not (a[:,2]&~a[:,1]).any()
              and len(receipt['read_windows'])>=12 and receipt['source_molecules']>=len(a)
              and check.source(cache/(sid+'.csi'))['sha256']==receipt['index_sha256'])
        check('Preparation recipe '+sid,receipt['recipe']==[check.source(f)['sha256'] for f in [root/'prepare_patterns.py',inp/'windows.tsv',root/'protocol.json']])
    # A second Tabix reader independently retrieves a complete local accession from its original BGZF.
    test_row=next(r for r in rows if r['tissue']=='Blood')
    source=root.parent/'raw_data/blood_methylomes_1TB/GSE186458'/test_row['url'].split('/')[-1]
    sid=test_row['sample'];counts=0;actual={}
    with pysam.TabixFile(str(source),index=str(cache/(sid+'.csi'))) as tab:
        for w in windows[::256]:
            start=int(w['first_cpg']);region0=int(w['region']);chrom=w['chrom']
            for line in tab.fetch(chrom,start-1,start+4095):
                chrom,pos,bits,ct=line.split('\t')[:4]
                pos=int(pos)-start
                if not 0<=pos<4096:continue
                o=pos%16;bits=bits[:16-o]
                if not any(val in 'CT' for val in bits):continue
                counts+=int(ct)
                if pos//16 in (31,107):
                    observed=sum(1<<(o+j) for j,v in enumerate(bits) if v in 'CT')
                    m=sum(1<<(o+j) for j,v in enumerate(bits) if v=='C')
                    key=(region0+pos//16,observed,m)
                    actual[key]=actual.get(key,0)+int(ct)
    check('Independent Tabix source reproduces all requested molecule counts',counts==check.json(cache/(sid+'.json'))['source_molecules'])
    a=np.load(cache/(sid+'.npz'))['reads'];sample=a[np.isin(a[:,0]%256,[31,107])]
    observed, freq=np.unique(sample,axis=0,return_counts=True)
    check('Independently decoded fragment patterns bound every sampled multiplicity',
          len(sample)>100 and all(actual.get(tuple(k),0)>=n for k,n in zip(observed,freq)))
    native=read_table(inp/'native_site_sources.tsv')
    for f in ['native_site_sources.tsv','GSE339321_family.soft.gz','GSE339321_originals.json']:check.source(inp/f)
    for r in native:
        sid=r['sample'];d=inp/'native_sites';rc=check.json(d/(sid+'.json'))
        a=np.load(d/(sid+'.npz'))['counts'];n,m,h=a[:,2:].T
        check('Paired 5mC and 5hmC site counts '+sid,check.source(d/(sid+'.npz'))['sha256']==rc['sha256']
              and (m+h<=n).all() and (n>0).all() and (m>0).any() and (h>0).any()
              and len(np.unique(a[:,:2],axis=0))==rc['sites']==len(a) and len(rc['windows'])==12
              and check.source(d/(sid+'.tbi.gz'))['sha256']==rc['index_sha256'])
    originals=check.json(inp/'GSE339321_originals.json')
    check('All submitted cortex modBAMs are marked for archive retrieval',len(originals)==len(native)==15 and
          all(any(location.get('rehydrationRequired') and not location.get('link') for location in paths)
              for items in originals.values() for filename,paths in items))
    smoke=check.json(root/'source_data/native_molecule_input_check.json')
    check('True joint-molecule inference is sensitive to exchanging 5mC and 5hmC only with separate channels',
          smoke['observed_5hmC']>0 and smoke['observed_5mC']>0 and smoke['molecules_with_measured_marks']>=128
          and smoke['maximum_fraction_change_when_swapping_marks']['attention_combined']<2.e-6
          and smoke['maximum_fraction_change_when_swapping_marks']['attention_separate']>1.e-6
          and smoke['decoder_sha256']==check.source(root.parent/'cpg_calling/scripts/04_count_full_cpg.py')['sha256']
          and smoke['input_code_sha256']==check.source(root/'native_molecules.py')['sha256'])
    return rows,native


def experiments(check,root,rows,native):
    for tissue in ['Blood','CNS','Native']:
        src=native if tissue=='Native' else [r for r in rows if r['tissue']==tissue]
        subjects={r['donor'] for r in src}
        tests=[]
        for fold in (1,2,3):
            tag=f'{tissue}_fold{fold}';model=root/'models'/tag
            fit=check.json(model/'fit.json')
            true_sites=tissue=='Native'
            script=root/('train_native.py' if true_sites else 'train.py')
            rule=root/('native_protocol.json' if true_sites else 'protocol.json')
            check(tag+' recorded recipe and training implementation',
                  fit['implementation']==check.source(script)['sha256'] and fit['protocol']==check.source(rule)['sha256'])
            train,test=set(fit['fit_donors']),set(fit['test_donors']);tests.append(test)
            check(tag+' training donors are disjoint from all held-out tissues and regions',not train&test and train|test==subjects
                  and all(any(r['cell']==c and r['donor'] in test for r in src) for c in fit['classes']))
            cache=root/'inputs'/('native_sites' if true_sites else 'patterns')
            check(tag+' fits use the audited input files',set(fit['samples'])=={r['sample'] for r in src} and
                  all(v==check.source(cache/(s+'.npz'))['sha256'] for s,v in fit['samples'].items()))
            check.source(model/'panel.npz')
            pred=root/'predictions'/(tag+'.npz');check.source(pred)
            with np.load(pred) as z:
                truth=z['truth'];methods=[k for k in z.files if k not in ('truth','classes','regions','seed')]
                check(tag+' known, empirical fractions and held-out cases',truth.shape==(240,len(fit['classes']))
                      and np.allclose(truth.sum(1),1,atol=1e-6) and list(z['classes'])==fit['classes']
                      and len(z['regions'])==96 and list(z['seed'])==[41,73,109])
                for m in methods:
                    neural='NNLS' not in m;p=z[m]
                    check(tag+' output shape and simplex '+m,
                          p.shape==((3,*truth.shape) if neural else truth.shape) and np.isfinite(p).all()
                          and np.min(p)>=0 and np.allclose(p.sum(-1),1,atol=1e-5))
                    if not neural:continue
                    for seed in z['seed']:check.source(model/f'{m}_{seed}.pt')
            cur=check.table(root/'source_data'/(tag+'_curves.tsv'))
            gg=cur.groupby(['method','seed'])
            check(tag+' complete measured epochs',len(gg)==(6 if true_sites else 9) and
                  all(list(g.epoch)==list(range(1,17)) for _,g in gg) and np.isfinite(cur[['training_loss','validation_TV_pp','training_TV_pp']]).all().all())
        check(tissue+' donors each occur once in the outer tests',sum(len(t) for t in tests)==len(set.union(*tests))==len(subjects))


def check_scores(check,root,out,old):
    summary,by_seed,by_type,decision=score.build(['Blood','CNS','Native'])
    for name,computed in [('performance',summary),('performance_by_seed',by_seed),('per_type',by_type)]:
        actual=check.table(root/'source_data'/(name+'.tsv'))
        pd.testing.assert_frame_equal(actual,computed,check_dtype=False,rtol=1e-8,atol=1e-8)
        check('Every entry recomputed from held-out predictions in '+name,len(actual)==len(computed))
    history=check.table(root/'source_data/training_history.tsv')
    expected=score.training_history()
    pd.testing.assert_frame_equal(history,expected,check_dtype=False,rtol=1e-8,atol=1e-8)
    for rel in history.source.unique():check.source(root.parents[1]/rel)
    check('All recorded training and development epochs are exported',len(history)>1000)
    from transformer_results import append_benchmarks
    summary,by_type=append_benchmarks(root.parents[1],summary,by_type)
    source=pd.read_csv(out/'Supplementary_Table_Figure_S3.csv')
    display=source.pop('method_label')
    acronyms=source.pop('method_acronym')
    check('Every scored method has a unique publication abbreviation', acronyms.eq(summary.method.map(ACRONYMS)).all()
          and acronyms.nunique()==summary.method.nunique())
    pd.testing.assert_frame_equal(source,summary,check_dtype=False,rtol=1e-8,atol=1e-8)
    check('Publication table names match the guide',display.eq(summary.method.map(SHORT)).all())
    check('Figure 4 adoption gates independently reapplied',decision==check.json(root/'source_data/decision.json') and
          decision['blood']==hist.core.load_json(root.parent/'provenance/blood_model_display.json')['adopted_method'])
    old=old[old.regime=='read']
    refit=score.reference_refit.decision()
    if refit:
        check('Refit decision reproduces its paired selection criteria', bool(refit['adopted']) == all(refit['gates'].values()))
        for f in score.reference_refit.evidence():check.source(f)
        if item := refit.get('blend_comparison'):
            check.verify(item)
            comparison = check.json(Path(item['path']))
            check.verify(comparison['table'])
            for dependency in comparison['inputs']:check.verify(dependency)
            candidate_run = Path(refit['calibration_directory']).parent
            measured, _, clinical = score.historical(refit_run=candidate_run)
            methods = [score.CONSENSUS, *score.ensembles.CANDIDATES]
            evaluated = check.table(Path(comparison['table']['path']))
            public = pd.DataFrame([row for row in measured if row['method'] in methods])[evaluated.columns]
            pd.testing.assert_frame_equal(evaluated,public,check_dtype=False,rtol=1e-8,atol=1e-8)
            recalculated = score.selection(measured,{m:clinical[m] for m in methods})
            check('All nine refitted blends use the recorded selection rule and held-out mixtures',
                  comparison['candidate_count'] == 9 and comparison['reporting_only'] == score.UNSEEN
                  and [r['refit_protocol'] for r in comparison['comparisons']] == recalculated['candidates'])
        if refit['adopted']:
            for item in refit['replacements'].values():check.verify(item)
            old=old[~old.method.isin(['BRM','encoder_decoder'])]
    comp=summary[summary.panel==score.FULL].merge(old,on=['partition','method'],suffixes=('','_old'))
    check('All original full-panel error and false-positive rates match the validated records',len(comp)==len(old) and
          all(np.allclose(comp[k],comp[k+'_old'],atol=.001) for k in ['mean_TV_pp','median_TV_pp']) and
          np.allclose(comp.absent_FPR_pct,comp.macro_FPR_pct,atol=.001))
    for p in score.OUTER+[score.EXTERNAL,score.UNSEEN]:
        part=p if p in score.OUTER else 'final'
        for path in [score.reference_refit.result_path(score.OLD/'predictions'/f'{part}__{p}__read.npz'),score.VAE/'predictions'/f'{part}__{p}.npz',score.VAE/'upstream_methylvi'/part/(p+'.npz')]:check.source(path)
        y,classes,models=score.old_set(part,p)
        keep=(y.astype(float)>=.05).any(0)
        for method,f in models.items():
            calls=(f.astype(float)>=.05)&np.isfinite(f).all(1)[:,None]
            independent=f1_score(y[:,keep].astype(float)>=.05,calls[:,keep],average='macro',zero_division=0)
            recorded=summary[(summary.panel==score.FULL)&(summary.partition==p)&(summary.method==method)].iloc[0].macro_f1
            check('Independent multilabel F1 '+p+' '+method,np.isclose(independent,recorded,atol=1e-9))
            if refit and refit['adopted'] and method in ('BRM','encoder_decoder',score.CONSENSUS):
                errors=np.where(np.isfinite(f).all(1),50*np.abs(f.astype(float)-y.astype(float)).sum(1),100.)
                row=summary[(summary.panel==score.FULL)&(summary.partition==p)&(summary.method==method)].iloc[0]
                check('Independent refitted fraction error '+p+' '+method,np.isclose(errors.mean(),row.mean_TV_pp))
    for path in [score.VAE/'upstream_methylvi/final/clinical.npz',score.VAE/'predictions/final__clinical.npz',score.reference_refit.result_path(score.OLD/'predictions/final__clinical__measured.npz')]:
        check.source(path)
    return summary,decision


def cohort_checks(check,root,summary,decision):
    from scipy.optimize import nnls
    fig=root.parent
    out=fig/'cns_fine/source_data'
    report=check.json(fig/'cns_fine/validation.json')
    rule=check.json(root/'cohort_policy.json')
    brain=check.json(out/'nnls_selection.json')
    members=rule['blood']['components']
    check('Consensus uses a fixed 50:50 weight',members=={'encoder_decoder':.5,'BRM':.5})
    with np.load(score.reference_refit.result_path(score.OLD/'predictions/final__clinical__measured.npz')) as data:
        inputs=check.json(score.reference_refit.result_path(score.OLD/'provenance/inputs.json'))
        with np.load(inputs['patients']['path']) as raw:names=raw['samples'][data['mask']].astype(str)
        cells=data['classes']
        direct=(data['pred_encoder_decoder'].astype(float)+data['pred_BRM'].astype(float))/2
        detail=check.table(root/'source_data/blood_clinical_consensus.tsv')
        def matrix(column):return detail.pivot(index='sample',columns='cell_type',values=column).loc[names,cells].to_numpy()
        check('Clinical blood components match the two final prediction archives',np.allclose(matrix('encoder_fraction'),data['pred_encoder_decoder'],rtol=0,atol=2e-11) and np.allclose(matrix('bayesian_fraction'),data['pred_BRM'],rtol=0,atol=2e-11))
        check('Every clinical consensus is the within-sample arithmetic mean',np.allclose(matrix('consensus_fraction'),direct,rtol=0,atol=2e-11))
        if decision['blood']==score.CONSENSUS:
            check('All 204 clinical selected fractions equal the raw-component mean',np.allclose(matrix('selected_fraction'),direct,rtol=0,atol=2e-11))
    for p in score.OUTER+[score.EXTERNAL,score.UNSEEN]:
        part=p if p in score.OUTER else 'final'
        y,cl,preds=score.old_set(part,p)
        direct=(preds['encoder_decoder'].astype(float)+preds['BRM'].astype(float))/2
        check('Exactly paired ensemble reproduction on '+p,np.allclose(preds[score.CONSENSUS],direct,rtol=0,atol=1e-12,equal_nan=True))
    sample=np.array([[.5,.5],[.5,.5]])
    alt=np.array([[.3,.7],[float('nan'),float('nan')]])
    check('An incomplete component forces an abstention for that sample alone',
          np.allclose(score.blood_consensus({'encoder_decoder':sample,'BRM':alt}),[[.4,.6],[np.nan,np.nan]],equal_nan=True))
    routes=check.table(root/'source_data/cohort_assignments.tsv')
    registry=check.table(Path(report['source']['path'])).set_index('sample')
    wanted={(s,p) for s,d in registry.domain.items() for p in (['Blood17'] if d=='blood' else ['Tian7','Zhou38'])}
    check('Every clinical library takes exactly the route defined by its registered domain',
          set(zip(routes['sample'],routes.atlas))==wanted and len(routes)==len(wanted) and all(
          r.method==decision[r.domain] and r.domain==registry.loc[r.sample,'domain'] and r.analysis_modbam==registry.loc[r.sample,'analysis_modbam']
          for r in routes.itertuples()))
    scores={m:[] for m in brain['candidates']}
    for ix,(atlas,filename,rec_key) in enumerate([('Tian7','tian_projections.tsv','tian_extractions'),('Zhou38','clinical_projections.tsv','extractions')]):
        bench=out/(atlas+'_benchmark.npz')
        check.source(bench)
        frame=check.table(out/filename)
        with np.load(bench) as data:
            classes=list(data['classes'])
            mat=check.table(Path(report['tian_atlas' if ix==0 else 'atlas']['path']))[classes].to_numpy()
            eligible=frame.groupby('sample').assessable.all()
            check('Clinical coverage and both benchmark masks '+atlas,
                  set(eligible[eligible].index)==set(data['development_mask'])==set(data['evaluation_mask']) and
                  dict(zip(routes[routes.atlas==atlas]['sample'],routes[routes.atlas==atlas].assessable))==eligible.to_dict())
            check('Recovery design has independent seeds and every type appears in 28 test mixtures per mask '+atlas,
                  brain['development_seed']!=brain['evaluation_seed'] and all(np.all(
                      (data['evaluation_truth'][data['evaluation_mask']==sid]>0).sum(0)==28) for sid in eligible[eligible].index))
            for m in brain['candidates']:
                y,p=data['development_truth'],data['development_'+m]
                tv=np.where(np.isfinite(p).all(1),50*np.abs(y-p).sum(axis=1),100)
                by_mask={sid:np.mean(tv[data['development_mask']==sid]) for sid in set(data['development_mask'])}
                check('Development error uses every eligible library equally '+atlas+' '+m,
                      all(np.isclose(v,brain['panels'][atlas][m]['mask_mean_TV_pp'][sid]) for sid,v in by_mask.items()))
                scores[m].append(np.mean(list(by_mask.values())))
                y,p=data['evaluation_truth'],data['evaluation_'+m]
                r=summary[(summary.panel=='CNS · '+atlas)&(summary.method==m)&(summary.partition=='within_atlas_evaluation')].iloc[0]
                f1=f1_score(y>=.05,(p>=.05)&np.isfinite(p).all(1)[:,None],average='macro',zero_division=0)
                check('Independent test-set F1 and total-variation error '+atlas+' '+m,
                      np.isclose(f1,r.macro_f1) and np.isclose(r.mean_TV_pp,np.mean(np.where(np.isfinite(p).all(1),50*np.abs(y-p).sum(1),100))))
        for item in report[rec_key]:
            event=check.json(Path(item['path']))
            if ix==0:
                path=next(Path(o['path']) for o in event['outputs'] if Path(o['path']).name=='brain_tian.npz')
                with np.load(path) as z:
                    n=np.bincount(z['marker_idx'],weights=z['n80'],minlength=len(mat))
                    m=np.bincount(z['marker_idx'],weights=z['m80'],minlength=len(mat))
            else:
                path=Path(event['output']['path'])
                with np.load(path) as z:
                    keep=(z['flags']&4)>0
                    n=np.bincount(z['cpg_idx'][keep],minlength=len(mat))
                    m=np.bincount(z['cpg_idx'][keep],weights=((z['flags'][keep]&8)>0),minlength=len(mat))
            sid=path.parent.name
            check.source(path)
            rows=frame[frame['sample']==sid].set_index('subtype').loc[classes]
            if not eligible[sid]:
                check('No numeric percentages for insufficient evidence '+atlas+' '+sid,rows.fraction.isna().all())
                continue
            keep=n>0
            method=decision['CNS']
            w=np.ones(sum(keep)) if method=='NNLS_uniform' else np.sqrt(np.minimum(n[keep],20))
            design=mat[keep]*w[:,None]
            observed=m[keep]/n[keep]*w
            fractions=rows.fraction.to_numpy()
            check('Displayed method matches the declared clinical fit '+atlas+' '+sid,rows.method.eq(method).all())
            depth_weights=np.sqrt(np.minimum(n[keep],20))
            old_coef,_=nnls(mat[keep]*depth_weights[:,None],m[keep]/n[keep]*depth_weights)
            baseline=old_coef/old_coef.sum() if old_coef.sum()>0 else np.full(len(old_coef),np.nan)
            check('The CNS source tables preserve the paired clinical depth-weighted NNLS comparator '+atlas+' '+sid,
                  np.allclose(rows.depth_nnls_fraction,baseline,rtol=0,atol=2e-8,equal_nan=True) and
                  np.allclose(rows.shift_from_depth_nnls_pp,100*(fractions-baseline),rtol=0,atol=2e-6,equal_nan=True))
            if method=='QP_simplex':
                # For this convex problem, simplex feasibility and the primal/dual KKT conditions
                # on the original measured CpGs are sufficient to certify the global minimum.
                gradient=design.T@(design@fractions-observed)/(w@w)
                used=fractions>1e-9
                level=gradient[used].mean()
                check('All clinical fractions satisfy the simplex constraints and optimality conditions '+atlas+' '+sid,
                      np.all(fractions>=-1e-11) and np.isclose(fractions.sum(),1,rtol=0,atol=1e-10)
                      and np.max(np.abs(gradient[used]-level))<2e-8 and np.all(gradient[~used]>=level-2e-8))
            else:
                coef,_=nnls(design,observed)
                check('Direct uncompressed scipy NNLS matches every displayed state '+atlas+' '+sid,
                      np.allclose(coef/coef.sum(),fractions,rtol=0,atol=2e-8))
    avg={m:np.mean(v) for m,v in scores.items()}
    winner=min(brain['candidates'],key=avg.get)
    baseline=rule['CNS']['incumbent']
    test=summary[summary.partition.eq('within_atlas_evaluation')].groupby('method')[['mean_TV_pp','macro_f1','assessment_rate']].mean()
    candidate,control=test.loc[winner],test.loc[baseline]
    confirmed=(candidate.mean_TV_pp<control.mean_TV_pp and
               candidate.macro_f1>=control.macro_f1-rule['CNS']['macro_F1_tolerance'] and
               candidate.assessment_rate>=control.assessment_rate)
    for estimator in {baseline,winner}:
        saved=brain['evaluation_confirmation'][estimator]
        check('Reported evaluation confirmation matches held-out fraction error, F1 and coverage '+estimator,
              np.allclose(test.loc[estimator],[saved['mean_TV_pp'],saved['macro_F1'],saved['assessment_rate']]))
    check('Development selection and held-out confirmation choose the model shown on both CNS panels',
          all(np.isclose(v,brain['development_mean_TV_pp'][m]) for m,v in avg.items()) and
          winner==brain['development_choice'] and (winner if confirmed else baseline)==report['method']==brain['method']==decision['CNS'])


def validate_blood_ensembles(check,root,summary,decision):
    experiment=score.ensembles
    protocol=check.json(root/'ensemble_protocol.json')
    expected,paired=score.ensemble_evidence()
    for name,frame in [('blood_ensemble_weights',expected),('blood_ensemble_scores',paired)]:
        pd.testing.assert_frame_equal(check.table(root/'source_data'/(name+'.tsv')),frame,check_dtype=False,atol=1e-9,rtol=1e-9)
    check('Nine distinct protocols were tested on six partitions plus the original comparator',
          len(protocol['candidates'])==9 and len(paired)==10*6 and (paired.groupby('partition').method.nunique()==10).all())
    refs=check.json(score.OLD/'provenance/inputs.json')['references']
    with np.load(refs['path']) as f:
        groups,role=f['group'],f['role']
    external=set(groups[np.isin(role,['external_sorted_test','unseen_donor_check'])])
    for part in score.OUTER+['final']:
        rec=check.json(experiment.CACHE/(part+'.json'))
        for item in [*rec['inputs'],rec['output']]:check.verify(item)
        with np.load(rec['output']['path']) as d:
            ix=d['profiles']
            donors=set(groups[ix[ix>=0]])
            check('Calibration uses only training-partition groups and all coverage masks '+part,
                  donors<=set(rec['calibration_groups']) and not donors&(set(rec['excluded_groups'])|external) and
                  len(d['y'])==rec['mixtures']==576 and np.array_equal(np.unique(d['mask'],return_counts=True)[1],np.full(12,48)))
        for name,group in expected[expected.partition==part].groupby('method'):
            check('Admissible state-independent weights '+part+' '+name,np.isclose(group.weight.sum(),1)
                  and (group.weight>=0).all() and set(group.component)==set(protocol['candidates'][name]))
    sample=np.array([[.2,.8],[.8,.2]])
    alternative=sample[:,::-1]
    truth=.7*sample+.3*alternative
    check('The exact total-variation fit recovers known interior and pure weights',
          np.allclose(experiment.tv_weights([sample,alternative],truth),[.7,.3]) and
          np.allclose(experiment.tv_weights([sample,alternative],alternative),[0,1]))
    data=summary[summary.panel==score.FULL].set_index(['partition','method'])
    for candidate in decision['candidates']:
        method=candidate['method']
        if method==score.CONSENSUS:continue
        for part,label in [('outer_pooled','pooled'),(score.EXTERNAL,'study')]:
            new,old=data.loc[(part,method)],data.loc[(part,score.CONSENSUS)]
            check('Promotion requires lower error and preserved detection '+part+' '+method,
                  candidate['gates'][label+'_gain_vs_consensus']==(new.mean_TV_pp<old.mean_TV_pp) and
                  candidate['gates'][label+'_f1_vs_consensus']==(new.macro_f1>=old.macro_f1-.01))
    check('The two selected predictions reconcile to the final clinical weight recipe',
          decision['selected_blood_weights']==(experiment.fitted('final')[0].get(decision['blood'])
          or (score.POLICY['blood']['components'] if decision['blood']==score.CONSENSUS else {decision['blood']:1.})))


def vector_canvas(check, out, number, record):
    stem = out / f'Supplementary_Figure_{number}'
    pdf = stem.with_suffix('.pdf')
    with tempfile.TemporaryDirectory() as tmp:
        xml = Path(tmp) / 'words.xml'
        subprocess.run(['pdftotext', '-bbox', str(pdf), str(xml)], check=True)
        pages = ET.parse(xml).getroot().findall('.//{*}page')
    check(f'S{number} is a single publication page', len(pages) == record['pages'] == 1)
    page = pages[0]
    width, height = (float(page.get(k)) for k in ('width', 'height'))
    words = page.findall('.//{*}word')
    check(f'S{number} manuscript canvas and printed text bounds',
          np.allclose([width, height], np.array(record['canvas_inches']) * 72, atol=.01)
          and len(words) > 120 and all(0 <= float(q.get('xMin')) < float(q.get('xMax')) <= width
          and 0 <= float(q.get('yMin')) < float(q.get('yMax')) <= height for q in words))
    svg = ET.parse(stem.with_suffix('.svg')).getroot()
    ids = [e.get('id') for e in svg.iter() if e.get('id')]
    nodes = {e.get('id'): e for e in svg.iter() if e.get('id')}
    check(f'S{number} is native vector with editable text and the expected panel letters',
          not svg.findall('.//{*}image') and not svg.findall('{*}svg') and len(nodes) == len(ids)
          and {k for k in ids if k.startswith('panel-')} == {'panel-' + p for p in record['panels']})
    with Image.open(stem.with_suffix('.png')) as im:
        check(f'S{number} PNG resolution and aspect ratio',
              np.allclose(im.size, np.array(record['canvas_inches']) * record['png_dpi'], atol=1))
    expected = {stem.with_suffix('.' + ext) for ext in ('svg', 'pdf', 'png')}
    expected.update((out / f'Supplementary_Table_Figure_S{number}.csv',
                     out / f'legends/Supplementary_Figure_{number}_caption.txt'))
    if number == 3:
        expected.update((out / 'index.html', out / 'source_data/panel_B_learning_curves.tsv'))
    else:
        expected.update((out / 'source_data/cell_type_detection.tsv', out / 'source_data/recall_by_cutoff.tsv'))
    check(f'S{number} public exports match the rendering receipt',
          {Path(o['path']) for o in record['outputs']} == expected)
    for item in record['outputs']:
        check.verify(item)
    txt = subprocess.check_output(['pdftotext', '-layout', str(pdf), '-'], text=True)
    return nodes, txt, words, height


def visible(nodes, key):
    return ''.join(nodes[key].itertext()).strip()


def tick_scale(axis, direction):
    """Map numeric tick values to positions in the editable SVG."""
    pairs = []
    for tick in axis.iter():
        if (tick.get('id') or '').startswith(direction + 'tick_'):
            pos = tick.find('.//{*}use')
            label = tick.find('.//{*}text')
            pairs.append((float(label.text.replace('−', '-')), float(pos.get(direction))))
    values, coords = np.array(pairs).T
    return np.polyfit(values, coords, 1)


def validate_learning_curves(check, out, nodes, wanted, ren):
    """Recover each plotted coordinate from SVG ticks and compare it with the epoch record."""
    from benchmark_figures import ACRONYMS

    source = pd.read_csv(out / 'source_data/panel_B_learning_curves.tsv', sep='\t')
    eligible = wanted.intersection({'bulk_vae', 'adult_bulk_vae', 'encoder_decoder', 'encoder_decoder_targeted', 'BRM_NN_hybrid', 'blood_region_transformer'})
    check('The epoch table covers each displayed estimator with measured epoch histories',
          set(source.method) == eligible and source.acronym.eq(source.method.map(ACRONYMS)).all())
    drawn = set()

    for method, data in source.groupby('method'):
        check('Final fit and three outer partitions available ' + method, set(data.partition) == {'final', *score.OUTER})
        for (part, stage, metric), series in data.groupby(['partition', 'stage', 'metric']):
            check('Trace points reference a single fitting record ' + method + ' ' + part + ' ' + stage + ' ' + metric,
                  series.source.nunique() == 1)
            raw = check.json(hist.PAPER / series.source.iloc[0])
            if method in ('bulk_vae', 'adult_bulk_vae'):
                expected = raw['history']
            elif method == 'blood_region_transformer':
                receipts = [r for r in raw['receipts'] if Path(r['path']).parent.name == part]
                for r in receipts: check.verify(r)
                expected = np.mean([check.json(Path(r['path']))['training_loss'] for r in receipts], axis=0)
            elif method == 'BRM_NN_hybrid':
                expected = [100 * r['validation_mean_TV'] for r in raw['history']]
            else:
                history = raw[method]['final_history' if stage == 'model_fit' else 'inner_history']
                expected = ([r['train_loss'] for r in history] if metric == 'training_loss' else
                            [100 * r['validation_mean_TV'] for r in history])
            check('Every epoch matches its original record ' + method + ' ' + part + ' ' + stage + ' ' + metric,
                  series.epoch.tolist() == list(range(1, len(expected) + 1)) and np.allclose(series.value, expected, rtol=1.e-10))
            if part != 'final':
                continue
            signature = method + '-' + stage + '-' + metric
            drawn.add('trace-' + signature)
            axis = nodes['curve-' + signature]
            path = nodes['trace-' + signature].find('{*}path').get('d')
            plotted = np.array(re.findall(r'[ML]\s*([+\-\d.eE]+)\s+([+\-\d.eE]+)', path), float)
            predicted = np.column_stack((np.polyval(tick_scale(axis, 'x'), series.epoch),
                                         np.polyval(tick_scale(axis, 'y'), expected)))
            check('Each printed curve matches the measured epoch values ' + signature,
                  plotted.shape == predicted.shape and np.allclose(plotted, predicted, atol=.002, rtol=0))
            band = data[(data.partition != 'final') & (data.stage == stage) & (data.metric == metric)].groupby('epoch').value
            envelope = band.agg(['min', 'max'])
            axis_x, axis_y = tick_scale(axis, 'x'), tick_scale(axis, 'y')
            artwork = nodes['fold-range-' + signature]
            poly = artwork.find('.//{*}path').get('d')
            points = np.array(re.findall(r'[ML]\s*([+\-\d.eE]+)\s+([+\-\d.eE]+)', poly), float)
            instance = artwork.find('.//{*}use')
            if instance is not None:
                points += [float(instance.get('x', 0)), float(instance.get('y', 0))]
            band_ok = True
            for epoch, minimum, maximum in envelope.itertuples():
                y_values = points[np.isclose(points[:, 0], np.polyval(axis_x, epoch), atol=.002, rtol=0), 1]
                limits = sorted(np.polyval(axis_y, [minimum, maximum]))
                band_ok &= bool(len(y_values)) and np.allclose([min(y_values), max(y_values)], limits, atol=.002, rtol=0)
            check('Shaded fold range reproduces every available fold extremum ' + signature, band_ok)
        check('The plot heading identifies its method ' + method,
              visible(nodes, 'curve-heading-' + method).split(' · ')[0]==ACRONYMS[method])
    check('One measured trace per axis and no unrelated pilot or blend trajectories',
          {k for k in nodes if k.startswith('trace-')} == drawn and
          {'curve-' + k.removeprefix('trace-') for k in drawn} ==
          {k for k in nodes if k.startswith('curve-') and not k.startswith('curve-heading-')})


def drawing_bounds(node):
    """Vector path dimensions in PDF points, including the anchors of rounded corners."""
    path=node.find('{*}path')
    coords=np.asarray(re.findall(r'[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?',path.get('d')),float).reshape(-1,2)
    return np.r_[coords.min(axis=0),coords.max(axis=0)]


def workflow_checks(check,nodes,words,ren,summary,decision):
    from input_workflow import MIXTURE_COLORS
    page_width,page_height=np.array(ren['canvas_inches'])*72
    check('S3 has separate training, learning, blood and atlas panels',
          ren['panels']==list('ABCD') and page_height/page_width <= 1.6
          and all(visible(nodes,'panel-'+k)==k for k in 'ABCD'))
    base=hist.PAPER/'Fig4'
    fractions=check.table(base/'read_attention/source_data/blood_clinical_consensus.tsv')
    palette=check.table(base/'source_data/blood_model_update/cell_palette.tsv').set_index('cell_type')
    matrix=fractions.pivot(index='sample',columns='cell_type',values='selected_fraction')[palette.index].dropna(how='all').sort_index()
    check('Archived blood matrix preserves Figure 4 donor order, types and normalized fractions',
          ren['clinical_matrix']=={'samples':list(matrix.index),'cell_types':list(matrix.columns)}
          and np.allclose(matrix.sum(axis=1),1) and matrix.notna().all().all())
    y,types,predictions=score.old_set('final',score.UNSEEN)
    p=predictions[decision['blood']]
    errors=50*np.abs(p-y).sum(axis=1)
    median=np.nanmedian(errors)
    idx=int(np.nanargmin(np.abs(errors-median)))
    ex=ren['benchmark_example']
    check('The illustrated mixture is the assessable unseen-donor example closest to the median error',
          ex['index']==idx and ex['states']==list(types) and ex['partition']==score.UNSEEN and ex['method']==decision['blood']
          and np.allclose(ex['known'],y[idx]) and np.allclose(ex['estimated'],p[idx])
          and np.allclose([ex['error_pp'],ex['median_assessable_error_pp']],[errors[idx],median])
          and f'{errors[idx]:.2f} pp' in visible(nodes,'mixture-example-error'))
    # Independently verify each displayed component, not just their final mean.
    architecture=ex["architecture"]
    check("Dense layers, output groups and attention head count",
          [visible(nodes,f"ed-units-{i}") for i in range(3)]==["512","256","64"]
          and (architecture["parent_groups"],architecture["types"],architecture["attention_heads"])==(9,17,4)
          and all(f"attention-head-{i}" in nodes for i in range(4)))
    obs=base/"blood_strategies/adult_bulk_vae/run_20261201/observations/final"
    with np.load(obs/f"{score.UNSEEN}.npz") as data:
        calls=data["calls"][idx]
        meth=data["meth"][idx]
        observed=np.flatnonzero(calls)
        check("CpG labels match the first three observed regions of the illustrated mixture",
              len(observed)==architecture["measured_regions"] and np.allclose(data["y"][idx],y[idx])
              and all(visible(nodes,f"read-count-{i}")==f"{meth[k]}/{calls[k]}" for i,k in enumerate(observed[:3])))
    series=[("known",y[idx]),("encoder_decoder",predictions["encoder_decoder"][idx]),
            ("BRM",predictions["BRM"][idx]),("estimated",p[idx])]
    for m,vector in series[1:3]:
        heights=[drawing_bounds(nodes[f"allocation-{m}-{k}"])[[1,3]] for k in range(len(vector))]
        check(f"All 17 fraction bars reproduce the {m} prediction",
              np.allclose(np.diff(heights,axis=1).ravel()/47,vector,atol=1e-7)
              and np.allclose(ex["components"][m],vector,atol=1e-7))
    dominant=np.argsort(-y[idx],kind='stable')[:3]
    rest=np.setdiff1d(np.arange(len(types)),dominant)
    for j,group in enumerate([*[np.array([i]) for i in dominant],rest]):
        color=MIXTURE_COLORS[j].lower()
        check('Mixture color key '+str(j), ex['groups'][j]['color'].lower()==color
              and 'fill: '+color in nodes[f'mixture-key-{j}'].find('{*}path').get('style'))
        name=palette.loc[types[group[0]],'display_label'] if j<3 else 'Other types'
        check('Printed mixture legend maps state group '+str(j),visible(nodes,f'mixture-group-{j}')==name)
        for source,vector in series:
            value=float(vector[group].sum())
            check(f'Component value {source} group {j}', np.isclose(ex['groups'][j][source],value,atol=1e-7))
            if j==0:
                check(f'Printed fraction for {source}',visible(nodes,'cd8-'+source)==f"{100*value:.1f}%")
            tag=f'mixture-{source}-{j}'
            if value:
                node=nodes[tag]
                b=drawing_bounds(node)
                check(f'Proportional {source} bar group {j}',
                      np.isclose((b[2]-b[0])/(page_width*.220),value,atol=1e-7)
                      and 'fill: '+color in node.find('{*}path').get('style'))
            else:
                check(f'Zero {source} group has no filled segment {j}',tag not in nodes)

    keys=[(score.FULL,'outer_pooled'),(score.FULL,score.EXTERNAL),(score.FULL,score.UNSEEN),
          ('CNS · Tian7','within_atlas_evaluation'),('CNS · Zhou38','within_atlas_evaluation')]
    scores=summary.set_index(['panel','partition','method'])
    for i,(panel_id,part) in enumerate(keys):
        method=decision['blood' if panel_id==score.FULL else 'CNS']
        row=scores.loc[(panel_id,part,method)]
        check('Mixture count '+panel_id+' '+part,visible(nodes,f'dataset-{i}-mixtures')==f'{row.mixtures:,.0f}')


def layout(check, out, summary, ren):
    from benchmark_figures import class_counts

    nodes, txt, words, height = vector_canvas(check, out, 3, ren)
    caption = (out / 'legends/Supplementary_Figure_3_caption.txt').read_text()
    check('S3 identifies the evaluation sets, keeps legends off the plots and spells out estimators',
          all(t in txt for t in ['Sorted blood cells','Neural network training','Encoder–decoder','Bayesian read mixture','GSE184269','GSE35069','Tian','Zhou'])
          and 'Supplementary Figure 3' not in txt and 'Supplementary Figure 3' in caption
          and 'gray bands' in caption and '5%' in caption and 'Supplementary Figure 4' in caption)
    design = ren['training_design']
    decision = check.json(hist.PAPER/'Fig4/read_attention/source_data/decision.json')
    workflow_checks(check,nodes,words,ren,summary,decision)
    components = {m: w for m,w in decision['selected_blood_weights'].items() if w > 0}
    check('Clinical blood weights and the CNS fitting choice are drawn directly from the policy',
          design['weights'] == components and design['cns'] == decision['CNS']
          and ACRONYMS[decision['blood']] in visible(nodes,'final-blood')
          and all(f'{w:.0%} {ACRONYMS[m]}' in visible(nodes,'workflow-blood-choice') for m,w in components.items()))
    run = Path(ren['run'])
    sources = check.json(score.reference_refit.result_path(run/'provenance/inputs.json'))
    with np.load(sources['references']['path']) as refs:
        include = np.isin(refs['role'], ['train','auxiliary_fine_reference']) & (refs['fine'] != '')
        groups = set(refs['group'][include])
        whole = {g for g in groups if g.endswith((':whole_study', ':unresolved_donors'))}
        outer = set(refs['group'][include & (refs['role'] == 'train')])
        auxiliary = set(refs['group'][include & (refs['role'] == 'auxiliary_fine_reference')])
        check('The split uses distinct donor and study groups, including fitting-only references',
              outer.isdisjoint(auxiliary) and groups == outer | auxiliary
              and design['outer_groups'] == len(outer) and design['auxiliary_groups'] == len(auxiliary)
              and design['study_blocks'] == len(whole) and design['donor_groups'] == len(groups - whole)
              and visible(nodes, 'blood-reference-groups') == f"{len(groups)} groups for train/test splits"
              and visible(nodes, 'blood-split-units') == f"{len(groups - whole)} donor groups + {len(whole)} whole studies"
              and f"{len(outer)} entered three-fold cross-validation" in caption
              and f"{len(auxiliary)} supplied additional fitting profiles only" in caption)
        check('Counts in A recover the fine-labelled reference pool from the training archive',
              all(design[k] == v for k,v in [('profiles',include.sum()),('studies',len(set(refs['study'][include]))),
                  ('groups',len(set(refs['group'][include]))),('blood_types',len(set(refs['fine'][include])))])
              and visible(nodes,'blood-reference-count')==f"{design['profiles']} methylation profiles"
              and visible(nodes,'blood-reference-scope')==f"{design['blood_types']} blood cell types · {design['studies']} studies")
    with np.load(sources['patients']['path']) as pts:
        masks = set(pts['samples'])
    routes = check.table(hist.PAPER/'Fig4/read_attention/source_data/cohort_assignments.tsv')
    fit = check.json(score.reference_refit.result_path(run/'models/final/encoder_decoder.json'))
    blood_applications = set(routes.loc[routes.atlas.eq('Blood17'), 'sample'])
    application_only = set()
    intake = PAPER/'run_settings/ont_nov2026_pool/state'
    if (intake/'clinical_sources.json').is_file():
        additions = set(check.json(intake/'clinical_sources.json')['samples'])
        application_only = set(check.json(intake/'blood_application/applied.json')['samples'])
        check('November blood libraries are application-only and retain their clinical route',
              application_only == blood_applications.intersection(additions) and masks.isdisjoint(additions))
    check('The clinical measurement and simulated training captions describe their actual inputs',
          masks.union(application_only) == blood_applications
          and design['patients'] == routes['sample'].nunique()
          and design['coverage_masks']==len(masks)
          and visible(nodes,'coverage-pattern-count')==f"{len(masks)} clinical maps"
          and visible(nodes,'mixture-input') == "Each cell type contributes a known fraction of the DNA"
          and 'DNA fractions summing to 100%' in caption
          and design['training_mixtures'] == fit['training_mixtures']
          and design['regions'] == fit['partition_panel_regions']
          and design['validation_mixtures'] == fit['inner_validation_mixtures']
          and (f"{fit['training_mixtures']:,} mixtures" in txt if 'encoder_decoder' in components else True)
          and design['patients']==27 and 'covered regions, CpG counts and estimated read depth' in caption)
    full = summary[summary.panel == score.FULL]
    blends = {score.CONSENSUS, *score.ensembles.CANDIDATES}
    singles = set(full.method) - blends
    pooled = full[full.partition.eq('outer_pooled')]
    def best(pool):
        df = pooled[pooled.method.isin(pool)].copy()
        df['components'] = [2 if m == score.CONSENSUS else len(score.ensembles.CANDIDATES.get(m,[m])) for m in df.method]
        df[['mean_TV_pp','macro_f1']] = df[['mean_TV_pp','macro_f1']].round(9)
        return df.sort_values(['mean_TV_pp','macro_f1','components','method'], ascending=[True,False,True,True]).iloc[0].method
    wanted = {decision['blood'], *components, 'blood_region_transformer', 'NNLS_incumbent', best(singles - {'blood_region_transformer','tuned_bulk_vae'}), best({m for m in singles if m.startswith('NNLS_')})}
    check('The blood display explicitly includes components and the strongest matched comparators',
          len(singles)==14 and len(blends)==10 and set(ren['blood_results_shortlist'])==wanted
          and {k.removeprefix('blood-abbr-') for k in nodes if k.startswith('blood-abbr-')} == wanted
          and all(visible(nodes,'blood-abbr-'+m)==ACRONYMS[m] for m in wanted))
    check('EB50 has equal contribution from both component models',
          components==decision['blood_consensus_weights']=={'encoder_decoder':.5,'BRM':.5})
    tuned=check.table(PAPER/'analyses/eb50_calibration/source_data/performance.tsv')
    for row in tuned.query("method=='EB50_temperature'").itertuples():
        if row.partition not in ('outer_pooled', score.UNSEEN, score.EXTERNAL):
            continue
        for metric,fmt in [('mean_TV_pp','.2f'),('macro_f1','.3f')]:
            check('Tuned score '+metric+' '+row.partition,
                 visible(nodes,f'blood-{metric}-{row.partition}-{row.method}-value')==format(getattr(row,metric),fmt))
    validate_learning_curves(check, out, nodes, wanted, ren)
    for r in full[full.method.isin(wanted) & full.partition.isin(['outer_pooled',score.EXTERNAL,score.UNSEEN])].itertuples():
        check('Printed blood scores ' + r.method + ' ' + r.partition,
              all(visible(nodes,f'blood-{f}-{r.partition}-{r.method}-value') == val for f,val in
                  [('macro_f1',f'{r.macro_f1:.3f}'),('mean_TV_pp',f'{r.mean_TV_pp:.2f}')]))
    for i, (name,pos,total) in enumerate(class_counts(summary)):
        check('Positive and tested cell types '+name,(pos,total)==[(14,17),(4,17),(5,17),(7,7),(38,38)][i])
        if i>=3:
            atlas=['Tian7','Zhou38'][i-3]
            check('Number of classes '+atlas,visible(nodes,'atlas-count-'+atlas)==str(total))
    atlas = summary[summary.partition == 'within_atlas_evaluation']
    displayed_cns={decision['CNS'], 'NNLS_depth' if decision['CNS']!='NNLS_depth' else 'QP_simplex'}
    for r in atlas[atlas.method.isin(displayed_cns)].itertuples():
        name = r.panel.split(' · ')[-1]
        check('The displayed CNS methods share the same evaluated atlas '+name+' '+r.method,
              all(visible(nodes,f'atlas-{name}-{r.method}-{field}-value')==val for field,val in
                  [('macro_f1',f'{r.macro_f1:.3f}'),('mean_TV_pp',f'{r.mean_TV_pp:.2f}')]))
    check('Both atlas rows identify the selected constrained method',
          all(visible(nodes,'brain-'+atlas+'-'+decision["CNS"])=='Constrained least squares' for atlas in ('Tian7','Zhou38')))
    check('Clinical coverage denominators agree with the routed sample list',
          all(design['coverage'][atlas]==[int(g.assessable.sum()),len(g)] for atlas,g in routes.groupby('atlas')))


def companion_checks(check, out, fig4, ren):
    from benchmark_figures import companion_directory
    from detection_figure import CMAP, EXPERIMENTS, MEASURES
    from matplotlib.colors import to_hex
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix, precision_score, recall_score

    directory = companion_directory(out)
    rec = ren['supp4']
    check('The companion occupies its own figure folder', Path(rec['directory']) == directory and directory != out)
    nodes, txt, _, _ = vector_canvas(check, directory, 4, rec)
    table = pd.read_csv(directory / 'Supplementary_Table_Figure_S4.csv').set_index('key')
    details = check.table(directory / 'source_data/cell_type_detection.tsv')
    curves = check.table(directory / 'source_data/recall_by_cutoff.tsv')
    caption = (directory / 'legends/Supplementary_Figure_4_caption.txt').read_text()
    check('S4 reference arrangement, distribution axes, and external legend',
          rec['panels'] == list('ABCD') and np.isclose(rec['canvas_inches'][0]/rec['canvas_inches'][1], 757/317)
          and rec['style_reference'].endswith('/PMC6829122.1/3691f2.jpg') and rec['style_reference'] in caption
          and all(visible(nodes, 'panel-'+p) == p for p in 'ABCD')
          and all(s in txt for s in ['Pooled recall', 'Precision', 'Specificity', 'Confusion matrices at 5%',
                                     'Type-balanced recall', 'Balanced accuracy', 'Pooled F1', 'Macro F1'])
          and all(s in caption for s in ['missed detections', 'each transfer once', 'within-atlas', 'macro recall']))

    keys = [part for key, *_ in EXPERIMENTS for part in ([key,key+'_comparison',key+'_challenger',key+'_dots'] if key=='blood' else [key,key+'_comparison'])]
    check('S4 includes the original NNLS and challenger on the same blood benchmark',
          list(table.index) == keys and set(details.key) == set(keys) and not details.duplicated(['key','cell_type']).any()
          and set(curves.key) == {e[0] for e in EXPERIMENTS} and not curves.duplicated(['key','call_cutoff_pct']).any())
    full = check.table(fig4/'read_attention/source_data/performance.tsv')
    pool = full[full.panel.eq(score.FULL) & full.partition.eq('outer_pooled')
                & full.method.str.startswith('NNLS_') & full.method.ne(ren['adopted'])].copy()
    pool[['mean_TV_pp','macro_f1']] = pool[['mean_TV_pp','macro_f1']].round(9)
    blood_baseline = pool.sort_values(['mean_TV_pp','macro_f1','method'], ascending=[True,False,True]).method.iloc[0]

    def points_match(tag, axis, dim, values):
        points = sorted(float(pt.get(dim)) for pt in nodes[tag].findall('.//{*}use'))
        expected = np.sort(np.polyval(tick_scale(nodes[axis], dim), np.asarray(values, float)))
        return len(points) == len(expected) and np.allclose(points, expected, atol=.002, rtol=0)

    def matches_tile(tag, value):
        return 'fill: ' + to_hex(CMAP(float(value))) in nodes[tag].find('{*}path').get('style')

    for key, label, dataset, partition, cohort in EXPERIMENTS:
        selected = ren['adopted' if cohort == 'blood' else 'brain_method']
        if cohort == 'blood':
            truth, classes, models = score.old_set('final', partition)
            comparator = blood_baseline
        else:
            atlas = dataset.split(' · ')[1]
            with np.load(fig4/'cns_fine/source_data'/(atlas+'_benchmark.npz')) as z:
                truth, classes = z['evaluation_truth'], z['classes']
                comparator = 'NNLS_depth' if selected != 'NNLS_depth' else 'QP_simplex'
                models = {m:z['evaluation_'+m] for m in (selected,comparator)}

        actual = truth.astype(float) >= .05
        present = actual.any(axis=0)
        pairs = [('selected',key,selected), ('comparison',key+'_comparison',comparator)]
        if cohort == 'blood':
            with np.load(fig4/'blood_strategies/region_attention_benchmark/results'/(partition+'.npz')) as z:
                np.testing.assert_array_equal(z['classes'].astype(str), classes.astype(str))
                np.testing.assert_allclose(z['y'],truth,rtol=0,atol=1.e-7)
                np.testing.assert_allclose(z['seed_predictions'].mean(axis=0), z['blood_region_transformer'],atol=1.e-7)
                models.update({m:z[m] for m in ['blood_region_transformer','NNLS_incumbent']})
            pairs.extend([('challenger', key+'_challenger',score.DEFAULT),('dots',key+'_dots','NNLS_incumbent')])
        for role, fit_key, method in pairs:
            row = table.loc[fit_key]
            estimate = np.asarray(models[method], float)
            valid = np.isfinite(estimate).all(axis=1)[:,None]
            called = (estimate >= .05) & valid
            a, b = actual.ravel(), called.ravel()
            tn, fp, fn, tp = confusion_matrix(a, b, labels=[False,True]).ravel()
            counts = dict(true_negative=tn, false_positive=fp, false_negative=fn, true_positive=tp)
            row_totals = dict(true_positive=tp+fn, false_negative=tp+fn, false_positive=fp+tn, true_negative=fp+tn)
            check('Benchmark, method and support ' + fit_key,
                  (row.label,row.panel,row.partition,row.method,row.role,row.benchmark) == (label,dataset,partition,method,role,key)
                  and (row.mixtures,row.types) == actual.shape and row.positive_types == present.sum()
                  and sum(counts.values()) == actual.size and visible(nodes,'fit-'+fit_key) == ACRONYMS[method]
                  and all(row[k] == v for k,v in counts.items()))

            cell = details[details.key.eq(fit_key)].set_index('cell_type').loc[classes.astype(str)]
            by_cell = dict(true_positive=(actual & called).sum(0), false_negative=(actual & ~called).sum(0),
                           false_positive=(~actual & called).sum(0), true_negative=(~actual & ~called).sum(0))
            check('Every per-type count and metadata field matches the original calls ' + fit_key,
                  len(cell) == actual.shape[1] and len(details[details.key.eq(fit_key)]) == len(cell)
                  and (cell[['label','panel','partition','method','role','benchmark']] ==
                       pd.Series(dict(label=label,panel=dataset,partition=partition,method=method,role=role,benchmark=key))).all().all()
                  and np.array_equal(cell.positives, actual.sum(0)) and
                  all(np.array_equal(cell[k], vs) for k,vs in by_cell.items()))
            ct, cm, cf, cn = [by_cell[k] for k in ('true_positive','false_negative','false_positive','true_negative')]
            with np.errstate(invalid='ignore', divide='ignore'):
                by_score = dict(precision=ct/(ct+cf), recall=ct/(ct+cm), specificity=cn/(cn+cf),
                                f1=np.where(present,2*ct/(2*ct+cf+cm),np.nan))
            check('Every defined per-type score and omitted denominator ' + fit_key,
                  all(np.allclose(cell[k], v, equal_nan=True, rtol=1e-10, atol=1e-12) for k,v in by_score.items()))
            cell_f1 = by_score['f1'][present]
            check('Bottom violin includes each eligible cell-type F1 ' + fit_key,
                  points_match('cell-f1-'+fit_key+'-points','axes-cell-f1','y',100*cell_f1))

            metrics = dict(precision=precision_score(a,b), recall=recall_score(a,b),
                           specificity=recall_score(a,b,pos_label=False), balanced_accuracy=balanced_accuracy_score(a,b),
                           type_balanced_recall=np.mean([recall_score(actual[:,i],called[:,i]) for i in np.flatnonzero(present)]),
                           micro_f1=f1_score(a,b), macro_f1=np.mean(cell_f1))
            for field,value in metrics.items():
                check('Independent score, printed value and colour ' + fit_key+' '+field,
                      np.isclose(row[field],value,rtol=1e-10,atol=1e-12)
                      and visible(nodes,f'metric-{fit_key}-{field}') == f'{100*value:.1f}'
                      and matches_tile(f'score-tile-{fit_key}-{field}', value))
            if role not in ('selected','challenger'):
                continue
            for field,value in counts.items():
                pct = value / row_totals[field]
                check('Confusion matrix cell, row percentage and colour ' + key+' '+field,
                      visible(nodes,f'count-{fit_key}-{field}') == f'{value:,}'
                      and visible(nodes,f'row-rate-{fit_key}-{field}') == f'{100*pct:.1f}%'
                      and matches_tile(f'confusion-tile-{fit_key}-{field}', pct))
            if role != 'selected':
                continue
            for field in ('precision','specificity'):
                vals = 100*by_score[field][np.isfinite(by_score[field])]
                yscale = tick_scale(nodes['axes-type-precision'],'y')
                bounds = drawing_bounds(nodes[f'box-{key}-{field}'])[[1,3]]
                check('Box quartiles and individual scores ' + key+' '+field,
                      points_match(f'points-{key}-{field}','axes-type-precision','y',vals)
                      and np.allclose(bounds,np.sort(np.polyval(yscale,np.percentile(vals,[25,75]))),rtol=0,atol=.002))
            cut = curves[curves.key.eq(key)].sort_values('call_cutoff_pct')
            thresholds = [1,2,3,5,7.5,10,15,20]
            hits = [int((actual & valid & (estimate >= v/100)).sum()) for v in thresholds]
            recalls = np.asarray(hits)/actual.sum()
            curve = nodes['curve-'+key].find('{*}path').get('d')
            drawn = np.asarray(re.findall(r'[ML]\s*([-+.0-9eE]+)\s+([-+.0-9eE]+)',curve),float)
            xy = np.column_stack([np.polyval(tick_scale(nodes['axes-recall'],'x'),thresholds),
                                  np.polyval(tick_scale(nodes['axes-recall'],'y'),100*recalls)])
            check('Recall curve recovers each frozen-threshold decision in data and print ' + key,
                  cut.call_cutoff_pct.tolist() == thresholds and cut.method.eq(method).all() and cut.known_cutoff_pct.eq(5).all()
                  and cut.known_positives.eq(actual.sum()).all() and np.array_equal(cut.true_positive,hits)
                  and np.allclose(cut.recall,recalls,rtol=1e-10,atol=1e-12)
                  and np.allclose(drawn,xy,rtol=0,atol=.002) and (np.diff(recalls)<=0).all())
    for field, _ in MEASURES:
        check('Right distribution contains all method scores for '+field,
              points_match('marginal-'+field+'-points','axes-across-fits','x',100*table[field]))
    example = re.search(r"fractions of (\d+)%, (\d+)% and (\d+)% estimated as (\d+)%, (\d+)% and (\d+)%", caption)
    known, estimated = np.array(example.groups(), dtype=int).reshape(2, 3)
    error = np.abs(known - estimated).sum() / 2
    check('The external legend gives the worked example and its composition error',
          known.sum() == estimated.sum() == 100 and f"{error:g} pp mixture error" in caption
          and 'example-error' not in nodes)



def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--science-only',action='store_true')
    parser.add_argument('--paper',type=Path,default=PAPER);parser.add_argument('--output',type=Path)
    a=parser.parse_args();paper=a.paper.resolve();out=(a.output or paper/'Supp3').resolve()
    hist.configure(paper,out);core=hist.core
    path=out/'provenance/validation.json'
    if a.science_only:
        v=core.load_json(path)
        if v['status']!='passed' or v['script']['sha256']!=core.sha256(HERE):raise ValueError('Supplement validation requires a full build')
        for item in v['scientific_files']:core.verify(item)
        if v['figure4_display_state']!=hist.display_state(Path(v['run']),v['adopted']):raise AssertionError('Figure 4 display changed')
        print('Supplementary scientific inputs and selected model verified.');return
    check=hist.Checks();r=paper/'Fig4/read_attention'
    try:
        ren=core.load_json(out/'provenance/rendering.json');run=Path(ren['run'])
        old,previous=historical(check,run)
        for k in ['patients','references']:
            item=check.json(score.reference_refit.result_path(run/'provenance/inputs.json'))[k];check.verify(item)
            check('Patient and reference input agreement '+k,ren['patient_inputs' if k=='patients' else k]['sha256']==item['sha256'])
        check.verify(ren['script'])
        for item in ren['inputs']:check.verify(item)
        for f in ('prepare_patterns.py','prepare_native_sites.py','native_molecules.py','train.py','train_native.py','score.py','blood_ensembles.py','calibrate_blood.py'):check.source(r/f)
        for f in ('historical_checks.py','method_art.py','input_workflow.py','model_diagrams.py','benchmark_figures.py','learning_curves.py','detection_figure.py','06_render.py','07_validate.py'):check.source(HERE.with_name(f))
        rows,native=patterns(check,r);experiments(check,r,rows,native)
        summary,decision=check_scores(check,r,out,old)
        cohort_checks(check,r,summary,decision);validate_blood_ensembles(check,r,summary,decision);layout(check,out,summary,ren)
        companion_checks(check,out,r.parent,ren)
        state=hist.display_state(run,decision['blood'])
        check('Correct Figure 4C display and clinical evaluation scope',state=='adopted_displayed' and decision['blood']==ren['adopted'] and previous['adopted']==score.DEFAULT and decision['CNS']==ren['brain_method']
              and not decision['clinical_ground_truth'] and not ren['clinical_accuracy_validated'])
        rec=dict(status='passed',completed_at=core.now(),script=core.stamp(HERE),run=str(run),adopted=decision['blood'],
                 figure4_display_state=state,checks=len(check.results),results=check.results,
                 clinical_accuracy_validated=False,biological_accuracy_validated=False,scientific_files=list(check.sources.values()),
                 scope='Original frozen adoption and bootstraps, all subsequent scores, input chemistry, donor-independent splits, models, figures and source tables.')
        core.write_json(path,rec)
    except Exception as ex:
        core.write_json(path,dict(status='failed',script=core.stamp(HERE),error=str(ex),completed_at=core.now(),biological_accuracy_validated=False))
        raise
    print('Passed',len(check.results),'checks for Supplementary Figures 3 and 4.')


if __name__=='__main__':main()
